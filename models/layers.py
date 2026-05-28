import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch.nn import MultiheadAttention as MHA

from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.data.batch import Batch


class MultiHeadAttention(nn.Module):
    def __init__(self, heads, d_model, dropout=0.1):
        super().__init__()

        self.d_model = d_model
        self.d_k = d_model // heads
        self.h = heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        bs = q.size(0)

        # perform linear operation and split into h heads

        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)
        q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

        # transpose to get dimensions bs * h * sl * d_model

        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)
        # calculate attention using function we will define next
        scores = self.attention(q, k, v, self.d_k, mask, self.dropout)

        # concatenate heads and put through final linear layer
        concat = scores.transpose(1, 2).contiguous().view(bs, -1, self.d_model)

        output = self.out(concat)

        return output

    def attention(self, q, k, v, d_k, mask=None, dropout=None):
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)
        scores = F.softmax(scores, dim=-1)

        if dropout is not None:
            scores = self.dropout(scores)

        output = torch.matmul(scores, v)
        return output


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.norm = Norm(d_model)

    def forward(self, x):
        residual = x
        x = self.linear_2(F.relu(self.linear_1(x)))
        x = self.dropout(x)
        x += residual
        x = self.norm(x)
        return x


class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()

        self.size = d_model
        # create two learnable parameters to calibrate normalisation
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm


class Attention(nn.Module):

    def __init__(self, hid_dim):
        super().__init__()
        self.hid_dim = hid_dim

        self.attn = nn.Linear(self.hid_dim * 2, self.hid_dim)
        self.v = nn.Linear(self.hid_dim, 1, bias=False)

    def forward(self, query, key, value, attn_mask):
        # query = [bath size, src len, hid dim]
        # key = [batch size, src len, candi num, hid dim]
        bs, src_len = query.shape[0], query.shape[1]
        candi_num = key.shape[-2]
        # repeat decoder hidden sate src_len times
        query = query.unsqueeze(-2).repeat(1, 1, candi_num, 1)

        energy = torch.tanh(self.attn(torch.cat((query, key), dim=-1)))

        attention = self.v(energy).squeeze(-1)
        attention = attention.masked_fill(attn_mask == 0, -1e10)
        # using mask to force the attention to only be over non-padding elements.
        scores = F.softmax(attention, dim=-1)
        weighted = torch.bmm(scores.reshape(bs*src_len, candi_num).unsqueeze(-2), value.reshape(bs*src_len, candi_num, -1)).squeeze(-2)
        weighted = weighted.reshape(bs, src_len, -1)

        return scores, weighted


class GNN(torch.nn.Module):
    def __init__(self, node_feature_size, output_embedding_size, num_layers, hidden_dim, heads, dropout):
        super(GNN, self).__init__()
        layer_sizes = [node_feature_size] + [hidden_dim] * (num_layers) + [output_embedding_size]

        self.layers = nn.ModuleList([GATConv(in_channels=layer_sizes[i], out_channels=layer_sizes[i+1], heads=heads[i], concat=False, dropout=dropout) for i in range(len(layer_sizes) - 1)])

    def forward(self, graph):
        x, edge_index = graph.x, graph.edge_index

        for i, neighbour_agg in enumerate(self.layers):
            x = neighbour_agg(x, edge_index)
            if i != len(self.layers) - 1:
                x = F.relu(x)
        return x


class MLP(torch.nn.Module):

    def __init__(self, input_dim, embed_dims, dropout=0, output_layer=False):
        super(MLP, self).__init__()
        layers = list()
        for embed_dim in embed_dims:
            layers.append(torch.nn.Linear(input_dim, embed_dim))
            # layers.append(torch.nn.BatchNorm1d(embed_dim))
            layers.append(torch.nn.ReLU())
            if dropout > 0:
                layers.append(torch.nn.Dropout(p=dropout))
            input_dim = embed_dim
        if output_layer:
            layers.append(torch.nn.Linear(input_dim, 1))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class Date2Vec(nn.Module):
    def __init__(self, in_dim, out_dim, act="sin"):
        super(Date2Vec, self).__init__()

        k1 = out_dim // 2
        k2 = out_dim // 2

        self.fc1 = nn.Linear(in_dim, k1)

        self.fc2 = nn.Linear(in_dim, k2)

        if act == 'sin':
            self.activation = torch.sin
        else:
            self.activation = torch.cos

    def forward(self, x):
        out1 = self.fc1(x)
        out2 = self.activation(self.fc2(x))
        out = torch.cat([out1, out2], dim=-1)
        return out


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model):
        super(TemporalEmbedding, self).__init__()

        second_size = 61
        minute_size = 61
        hour_size = 25
        weekday_size = 8
        day_size = 33
        month_size = 14

        Embed = nn.Embedding
        self.second_embed = Embed(second_size, d_model)
        self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        # self.day_embed = Embed(day_size, d_model)
        # self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()

        second_x = self.second_embed(x[:, 5])
        minute_x = self.minute_embed(x[:, 4])
        hour_x = self.hour_embed(x[:, 3])
        weekday_x = self.weekday_embed(x[:, 2])
        # day_x = self.day_embed(x[:, :, 1])
        # month_x = self.month_embed(x[:, :, 0])

        return second_x + minute_x + hour_x + weekday_x


class ODTEncoder(nn.Module):

    def __init__(self, parameters):
        super().__init__()
        self.sin_flag = parameters.sin_flag

        self.node_embedding = nn.Embedding(parameters.seg_size + 1, parameters.id_emb_dim)
        self.deep_mlp = MLP(1 + parameters.id_emb_dim * 2, (parameters.hid_dim, ))
        if self.sin_flag:
            self.d2vec = Date2Vec(in_dim=6, out_dim=parameters.hid_dim)

    def calc_azimuth(self, vecs):
        north = torch.ones((vecs.shape[0], 1), device=vecs.device)
        unit = torch.cat([north, vecs[:, 1:]], dim=-1)
        cos_value = F.cosine_similarity(vecs, unit, dim=-1).unsqueeze(-1)
        return cos_value

    def forward(self, o_seg, d_seg, depart, discrete_depart):
        o_embed = self.node_embedding(o_seg)
        d_embed = self.node_embedding(d_seg)
        deep_output = self.deep_mlp(torch.cat([depart.float().unsqueeze(-1), o_embed, d_embed],  dim=-1))
        if self.sin_flag:
            vec_time = self.d2vec(discrete_depart)
            deep_output = deep_output + vec_time

        return deep_output


class NextSegPred(nn.Module):
    def __init__(self, parameters):
        super(NextSegPred, self).__init__()
        self.traffic_flag = parameters.traffic_flag
        self.candi_future_flag = parameters.candi_future_flag
        self.da_norm_flag = parameters.da_norm_flag
        self.direct_flag = parameters.direct_flag
        self.candi_hist_flag = parameters.candi_hist_flag
        self.cos_threshold = parameters.cos_threshold

        nbrs = 1 + rnn_utils.pad_sequence(parameters.edge_nbrs, batch_first=True, padding_value=-1)
        nbr_mask = rnn_utils.pad_sequence(parameters.nbr_mask, batch_first=True, padding_value=0)
        self.max_deg = nbrs.shape[1]
        self.nbrs = torch.cat([torch.zeros((1, nbrs.shape[1]), dtype=torch.int64), nbrs], dim=0)
        self.nbr_mask = torch.cat([torch.zeros((1, nbrs.shape[1]), dtype=torch.float32), nbr_mask], dim=0)

        self.mask_size = 10
        dam_data = parameters.dam_data
        dam = torch.sparse_coo_tensor(indices=dam_data[:, :2].transpose(), values=dam_data[:, 2], size=(parameters.seg_size + 1, parameters.seg_size + 1), dtype=torch.float32)

        self.dam_row = dam.to_sparse_csr()
        self.dam_col = dam.t().to_sparse_csr()
        self.id_size = parameters.id_size

        self.cord_edge = nn.Embedding.from_pretrained(torch.cat([torch.zeros(1, 2), torch.from_numpy(parameters.edge_cord)], dim=0), freeze=True)
        if self.direct_flag:
            self.cord_src = nn.Embedding.from_pretrained(
                torch.cat([torch.zeros(1, 2), torch.from_numpy(parameters.edge_bp)], dim=0), freeze=True)
            self.cord_dst = nn.Embedding.from_pretrained(
                torch.cat([torch.zeros(1, 2), torch.from_numpy(parameters.edge_ep)], dim=0), freeze=True)

        self.emb_edge = nn.Embedding(parameters.seg_size + 1, parameters.id_emb_dim * 4)

        candi_dim = parameters.id_emb_dim * 4 + 2
        if self.candi_future_flag:
            self.n3o_flag = True
            self.emb_future = nn.Embedding(parameters.seg_size + 1, parameters.id_emb_dim * 4)
            if self.n3o_flag:
                nbrs3 = 1 + rnn_utils.pad_sequence(parameters.ls_nbr3, batch_first=True, padding_value=-1)
                mask_nbr3 = rnn_utils.pad_sequence(parameters.mask_nbr3, batch_first=True, padding_value=0)
                self.max_num3 = nbrs3.shape[1]
                self.nbrs3 = torch.cat([torch.zeros((1, nbrs3.shape[1]), dtype=torch.int64), nbrs3], dim=0)
                self.mask_nbr3 = torch.cat([torch.zeros((1, nbrs3.shape[1]), dtype=torch.float32), mask_nbr3], dim=0)
            self.attn_future = MHA(parameters.id_emb_dim * 4, parameters.heads, parameters.dropout, batch_first=True)
            candi_dim += parameters.id_emb_dim * 4
        if self.candi_hist_flag:
            tt_dists = torch.from_numpy(parameters.tt_distribution)
            tt_dist_dim = tt_dists.shape[-1]
            self.tt_dists = torch.cat([torch.zeros_like(tt_dists[:, :1]), tt_dists], dim=1)

            self.tt_distribution_linear = nn.Linear(tt_dist_dim, parameters.hid_dim // 2)
            candi_dim += parameters.hid_dim // 2
            if self.traffic_flag:
                self.his_speed_layer = nn.Linear(tt_dist_dim, parameters.hid_dim // 2)

                self.attn_speed = MHA(parameters.hid_dim // 2, parameters.heads, parameters.dropout, batch_first=True)

                candi_dim += parameters.hid_dim // 2

        self.candi_linear = nn.Sequential(
            nn.Linear(candi_dim, parameters.hid_dim * 2),
            nn.ReLU(),
            nn.Dropout(p=parameters.dropout),
            nn.Linear(parameters.hid_dim * 2, parameters.hid_dim)
        )

    def to(self, device):
        super().to(device)
        self.dam_row = self.dam_row.to(device)
        self.dam_col = self.dam_col.to(device)
        self.nbrs = self.nbrs.to(device)
        self.nbr_mask = self.nbr_mask.to(device)
        if self.candi_hist_flag:
            self.tt_dists = self.tt_dists.to(device)
        if self.candi_future_flag:
            if self.n3o_flag:
                self.nbrs3 = self.nbrs3.to(device)
                self.mask_nbr3 = self.mask_nbr3.to(device)

    def get_da_values(self, nbrs, des_cols, idx):
        rows = idx.unsqueeze(-1).repeat(1, self.max_deg).reshape(-1).long()
        cols = nbrs.reshape(-1)
        da_values = des_cols[rows, cols].reshape(-1, self.max_deg)

        return da_values.unsqueeze(-1)

    def get_cos_values(self, src_seq, dest_geo, nbrs):
        curr_geo = self.cord_edge(src_seq).unsqueeze(1).repeat(1, self.max_deg, 1)
        dest_geo = dest_geo.unsqueeze(1).repeat(1, self.max_deg, 1)
        nbrs_geo = self.cord_edge(nbrs)

        vec_sd = dest_geo - curr_geo
        vec_seg = nbrs_geo - curr_geo
        cos1 = F.cosine_similarity(vec_seg, vec_sd, dim=-1).unsqueeze(-1)
        return cos1

    def get_cos_nbrs3(self, src_seq, dest_geo, nbrs3, n3o_size):
        curr_dst = self.cord_dst(src_seq)
        nbrs3_src = self.cord_src(nbrs3)
        nbrs3_dst = self.cord_dst(nbrs3)

        vec_sd = (dest_geo - curr_dst).unsqueeze(1).repeat(1, self.max_deg, 1).reshape(-1, 2)
        vec_sd = vec_sd.unsqueeze(1).repeat(1, n3o_size, 1)
        vec_seg = nbrs3_dst - nbrs3_src
        cos1 = F.cosine_similarity(vec_seg, vec_sd, dim=-1)
        flag = cos1 > self.cos_threshold
        return flag

    def forward(self, src_seq, des_cols, idx_curr, dest_geo, t_idx, slots_all):
        device = src_seq.device
        batch_size = src_seq.shape[0]

        nbrs_mask = self.nbr_mask[src_seq]
        nbrs = self.nbrs[src_seq]

        cos_values = self.get_cos_values(src_seq, dest_geo, nbrs)
        da_values = self.get_da_values(nbrs, des_cols, idx_curr)
        if not self.da_norm_flag:
            da_values = F.softmax(da_values, dim=1)

        nbrs_emb = self.emb_edge(nbrs)
        input_emb = torch.cat([nbrs_emb, da_values, cos_values], dim=-1)

        if self.candi_future_flag:
            tmp_ids = nbrs.reshape(-1)
            if self.n3o_flag:
                mask_nbrs3 = self.mask_nbr3[tmp_ids]
                nbrs3_lens = mask_nbrs3.sum(-1).long()
                nbr_valid_len = nbrs3_lens.max()
                mask_nbrs3 = mask_nbrs3[:, :nbr_valid_len].bool()

                nbrs3 = self.nbrs3[tmp_ids][:, :nbr_valid_len]
                if self.direct_flag:
                    nbrs3_cos_flag = self.get_cos_nbrs3(src_seq, dest_geo, nbrs3, nbr_valid_len)
                    mask_nbrs3 = mask_nbrs3 & nbrs3_cos_flag
                mask_nbrs3 = ~mask_nbrs3
                mask_nbrs3[:, 0] = False
                nbrs3_emb = self.emb_future(nbrs3)
                future_emb, _ = self.attn_future(nbrs_emb.reshape(batch_size * self.max_deg, 1, -1), nbrs3_emb, nbrs3_emb, key_padding_mask=mask_nbrs3, need_weights=False)
            else:
                idx = torch.arange(batch_size * self.max_deg, dtype=torch.int, device=device)
                ones = torch.ones(batch_size * self.max_deg, dtype=torch.int, device=device)
                src_sparse = torch.sparse_coo_tensor(indices=torch.vstack([idx, tmp_ids]), values=ones,
                                                     size=(batch_size * self.max_deg, self.id_size), dtype=torch.float32,
                                                     device=device).to_sparse_csr()
                src_rows = torch.matmul(src_sparse, self.dam_row).to_dense()
                ranks = torch.min(src_rows, des_cols.unsqueeze(1).repeat(1, self.max_deg, 1).reshape(-1, self.id_size))
                weights, candidates = torch.topk(ranks, k=self.mask_size, dim=-1)
                nbrs3_emb = self.emb_future(candidates)
                future_emb, _ = self.attn_future(nbrs_emb.reshape(batch_size * self.max_deg, 1, -1), nbrs3_emb, nbrs3_emb, key_padding_mask=None, need_weights=False)

            future_emb = future_emb.reshape(batch_size, self.max_deg, -1)
            input_emb = torch.cat([input_emb, future_emb], dim=-1)
        if self.candi_hist_flag:
            slots_idx = slots_all.unsqueeze(-1).repeat(1, self.max_deg)
            dist_emb = self.tt_distribution_linear(self.tt_dists[slots_idx, nbrs])

            input_emb = torch.cat([input_emb, dist_emb], dim=-1)

            if self.traffic_flag:
                tc_idx = t_idx.unsqueeze(1).repeat(1, self.max_deg, 1)
                candi_idx = nbrs.unsqueeze(-1).repeat(1, 1, t_idx.shape[-1])
                speeds = self.tt_dists[tc_idx.reshape(batch_size * self.max_deg, -1), candi_idx.reshape(batch_size * self.max_deg, -1)]
                speeds = self.his_speed_layer(speeds)

                query = dist_emb.reshape(batch_size * self.max_deg, 1, -1)
                speed_emb, _ = self.attn_speed(query, speeds, speeds, key_padding_mask=None, need_weights=False)
                speed_emb = speed_emb.reshape(batch_size, self.max_deg, -1)

                input_emb = torch.cat([input_emb, speed_emb], dim=-1)

        candi_emb = self.candi_linear(input_emb)

        return candi_emb, nbrs, nbrs_mask, da_values, cos_values


class NoisyTopkGating(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(NoisyTopkGating, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.linear_topkgating = nn.Linear(n_embed, num_experts)
        self.noisy_flag = True
        if self.noisy_flag:
            self.linear_noise =nn.Linear(n_embed, num_experts)

    def forward(self, emb):
        logits = self.linear_topkgating(emb)
        if self.noisy_flag and self.training:
            noise_logits = self.linear_noise(emb)
            noise = torch.randn_like(logits)*F.softplus(noise_logits)
            logits = logits + noise

        _, indices = logits.topk(self.top_k, dim=-1)
        mask = F.one_hot(indices, num_classes=self.num_experts).sum(dim=-2)
        sparse_logits = logits.masked_fill(mask == 0, -1e6)
        gating_output = F.softmax(sparse_logits, dim=-1)
        return gating_output, mask, F.softmax(logits, dim=-1)


class Regressor(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Regressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(output_dim * 3, 1 * output_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(1 * output_dim, output_dim),
        )

    def forward(self, emb_q, emb_prog, emb_g):
        fuse = torch.cat([emb_q, emb_prog, emb_g], dim=-1)
        fuse = self.net(fuse)
        return fuse


class SparseMoE(nn.Module):
    def __init__(self, n_embed, num_experts, top_k):
        super(SparseMoE, self).__init__()
        self.router = NoisyTopkGating(n_embed, num_experts, top_k)
        self.experts = nn.ModuleList([Regressor(n_embed, n_embed) for _ in range(num_experts)])
        self.top_k = top_k

    def forward(self, emb_q, emb_prog, emb_g):
        gating_output, masks, softmax_gating_output = self.router(emb_prog)

        gating_output = gating_output.permute(1, 0).unsqueeze(-1)
        final_output = torch.zeros_like(emb_prog)

        for i, expert in enumerate(self.experts):
            final_output += expert(emb_q, emb_prog, emb_g) * gating_output[i]

        return final_output, softmax_gating_output


class SegTimeEstimator(torch.nn.Module):

    def __init__(self, parameters):
        super(SegTimeEstimator, self).__init__()
        self.graph_flag = parameters.graph_flag
        self.star_flag = False

        if self.graph_flag:
            tt_dists = torch.from_numpy(parameters.tt_distribution)
            self.tt_dist_dim = tt_dists.shape[-1]
            self.hists_out_dim = parameters.hid_dim // 2
            self.tt_dists = torch.cat([torch.zeros_like(tt_dists[:, :1]), tt_dists], dim=1)
            self.tt_distribution_linear = nn.Sequential(
                nn.Linear(self.tt_dist_dim, self.hists_out_dim),
                nn.ReLU()
            )

            graph_dim = parameters.hid_dim // 2
            self.attn_temporal = MHA(parameters.hid_dim // 2, parameters.heads, parameters.dropout, batch_first=True)
            self.attn_spatial = MHA(parameters.hid_dim // 2, parameters.heads, parameters.dropout, batch_first=True)
            if self.star_flag:
                self.edge_index_set = np.array(parameters.edge_index, dtype=object)
                self.GNN = GNN(
                    node_feature_size=self.tt_dist_dim,
                    output_embedding_size=self.hists_out_dim,
                    num_layers=parameters.gat_num_layers,
                    hidden_dim=parameters.gat_num_hidden,
                    heads=parameters.gat_heads,
                    dropout=parameters.dropout
                )
                graph_dim += parameters.hid_dim // 2
            nbrs1 = 1 + rnn_utils.pad_sequence(parameters.ls_nbr1, batch_first=True, padding_value=-1)
            mask_nbr1 = rnn_utils.pad_sequence(parameters.mask_nbr1, batch_first=True, padding_value=0)
            self.nbrs1 = torch.cat([torch.zeros((1, nbrs1.shape[1]), dtype=torch.int64), nbrs1], dim=0)
            self.mask_nbr1 = torch.cat([torch.zeros((1, nbrs1.shape[1]), dtype=torch.float32), mask_nbr1], dim=0)
            graph_dim += parameters.hid_dim
            self.fuse_linear = nn.Linear(graph_dim, parameters.hid_dim)

        self.mSTE = SparseMoE(parameters.hid_dim, parameters.num_experts, parameters.topk)
        self.out_layer = MLP(parameters.hid_dim, (parameters.hid_dim * 1,), dropout=parameters.dropout, output_layer=True)

    def to(self, device):
        super().to(device)
        if self.graph_flag:
            self.tt_dists = self.tt_dists.to(device)
            self.nbrs1 = self.nbrs1.to(device)
            self.mask_nbr1 = self.mask_nbr1.to(device)

    def graph_one(self, edges, hists, node_num):
        feats = hists[:, :, :node_num].reshape(-1, self.tt_dist_dim)
        pyg_G = Data(x=feats, edge_index=edges)
        return pyg_G

    # can construct graph offline
    def get_graph(self, curr_ids, nbrs1, nbrs1_len, t_graph):
        batch_size, days, window_size = t_graph.shape
        nbrs1_len = nbrs1_len.clip(min=1)
        graph_base = self.edge_index_set[curr_ids.detach().cpu()]
        segs = nbrs1.reshape(batch_size, 1, 1, -1).repeat(1, days, window_size, 1).reshape(-1)
        slots = t_graph.unsqueeze(-1).repeat(1, 1, 1, nbrs1.shape[-1]).reshape(-1)
        dists = self.tt_dists[slots, segs].reshape(batch_size, days, window_size, -1, self.tt_dist_dim)
        graphs = []
        offsets = [0]
        for i in range(batch_size):
            g = self.graph_one(graph_base[i], dists[i], nbrs1_len[i])
            graphs.append(g)
            offsets.append(offsets[-1] + g.num_nodes)
        return graphs, offsets

    def forward(self, odt4eta, curr_out, curr_ids, slots_all, t_idx, t_graph):
        batch_size = odt4eta.shape[0]
        device = odt4eta.device

        if self.graph_flag:
            hist_emb = self.tt_distribution_linear(self.tt_dists[slots_all, curr_ids])

            seg_ids = curr_ids.unsqueeze(1).repeat(1, t_idx.shape[1])
            speeds = self.tt_dists[t_idx.reshape(-1), seg_ids.reshape(-1)]
            speeds = self.tt_distribution_linear(speeds).reshape(batch_size, t_idx.shape[1], -1)
            temporal_emb, _ = self.attn_temporal(hist_emb.unsqueeze(1), speeds, speeds, key_padding_mask=None, need_weights=False)

            mask_nbrs1 = self.mask_nbr1[curr_ids]
            nbrs1_lens = mask_nbrs1.sum(-1).long()
            nbr_valid_len = nbrs1_lens.max()

            nbrs1 = self.nbrs1[curr_ids][:, :nbr_valid_len]

            slots_idx = slots_all.unsqueeze(-1).repeat(1, nbr_valid_len)
            nbrs1_emb = self.tt_distribution_linear(self.tt_dists[slots_idx, nbrs1])
            mask_nbrs1 = ~mask_nbrs1[:, :nbr_valid_len].bool()
            mask_nbrs1[:, 0] = False

            spatial_emb, _ = self.attn_spatial(hist_emb.unsqueeze(1), nbrs1_emb, nbrs1_emb, key_padding_mask=mask_nbrs1, need_weights=False)

            hist_emb = torch.cat([hist_emb, temporal_emb.squeeze(1), spatial_emb.squeeze(1)], dim=-1)
            if self.star_flag:
                graphs, g_offsets = self.get_graph(curr_ids, nbrs1, nbrs1_lens, t_graph)
                batch_g = Batch.from_data_list(graphs).to(device)
                g_out = self.GNN(batch_g)[g_offsets[:-1]]
                hist_emb = torch.cat([hist_emb, g_out], dim=-1)

            hist_emb = self.fuse_linear(hist_emb)
        else:
            hist_emb = torch.zeros_like(curr_out, device=device)

        emb_y, softmax_gating_output = self.mSTE(odt4eta, curr_out, hist_emb)
        hat_y = self.out_layer(emb_y)

        return hat_y.squeeze(-1), emb_y


def sequence_mask(X, valid_len, value=0.):
    """Mask irrelevant entries in sequences."""

    maxlen = X.size(1)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    X[~mask] = value
    return X


def sequence_mask3d(X, valid_len, valid_len2, value=0.):
    """Mask irrelevant entries in sequences."""

    maxlen = X.size(1)
    maxlen2 = X.size(2)
    mask = torch.arange((maxlen), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len[:, None]
    mask2 = torch.arange((maxlen2), dtype=torch.float32,
                        device=X.device)[None, :] < valid_len2[:, None]
    mask_fin = torch.bmm(mask.float().unsqueeze(-1), mask2.float().unsqueeze(-2)).bool()
    X[~mask_fin] = value
    return X
