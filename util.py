from collections import OrderedDict

import math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tqdm import tqdm


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


class LimitedSizeDict(OrderedDict):
    def __init__(self, *args, **kwds):
        self.size_limit = kwds.pop("size_limit", None)
        OrderedDict.__init__(self, *args, **kwds)
        self._check_size_limit()

    def __setitem__(self, key, value):
        OrderedDict.__setitem__(self, key, value)
        self._check_size_limit()

    def _check_size_limit(self):
        if self.size_limit is not None:
            while len(self) > self.size_limit:
                OrderedDict.popitem(self, last=False)

    def get(self, key):
        res = OrderedDict.get(self, key)
        OrderedDict.move_to_end(self, key, last=True)
        return res


def find_k_hop_neighbors(graph, start_node, k, reverse=False):
    # Initialize a queue for BFS
    queue = [(start_node, 0)]  # (current_node, current_hop)
    visited = set()
    three_hop_neighbors = set()

    while queue:
        current_node, current_hop = queue.pop(0)

        # If we have reached the k-hop level, add the node to the result set
        if 0 < current_hop <= k:
            three_hop_neighbors.add(current_node)

        # If we have exceeded k hops, stop processing this branch
        if current_hop >= k:
            continue

        # Mark the current node as visited
        if current_node not in visited:
            visited.add(current_node)

            func = graph.successors
            if reverse:
                func = graph.predecessors
            # Add neighbors to the queue with incremented hop count
            for neighbor in func(current_node):
                if neighbor not in visited:
                    queue.append((neighbor, current_hop + 1))

    return three_hop_neighbors


def build_graph(predec, succ, window_size, day_size):
    base_src = np.array(list(range(1, len(predec) + 1)) + [0] * len(succ))
    base_trg = np.array([0] * len(predec) + list(range(1 + len(predec), len(succ) + 1 + len(predec))))
    slot_num_smooth = window_size * 2 + 1
    slot_num_period = day_size * 2 + 1
    node_num = len(predec) + len(succ) + 1
    e_src = []
    e_trg = []
    for i in range(slot_num_period):
        for j in range(slot_num_smooth):
            src_tmp = base_src + (i * slot_num_smooth + j) * node_num
            trg_tmp = base_trg + (i * slot_num_smooth + j) * node_num
            e_src.extend(src_tmp.tolist())
            e_trg.extend(trg_tmp.tolist())

    e_src_period = []
    e_trg_period = []
    for node in range(node_num * slot_num_smooth):
        tmp_nodes = []
        for i in range(1, day_size + 1):
            tmp_nodes.append(node + i * (node_num * slot_num_smooth))
        tmp_nodes.append(node)
        for i in range(day_size + 1, day_size * 2 + 1):
            tmp_nodes.append(node + i * (node_num * slot_num_smooth))
        for src, trg in zip(tmp_nodes[:-1], tmp_nodes[1:]):
            e_src_period.append(src)
            e_trg_period.append(trg)

    e_src_smooth = []
    e_trg_smooth = []
    for i in range(slot_num_period):
        node_base = i * slot_num_smooth * node_num
        for node in range(node_base, node_base + node_num):
            tmp_nodes = []
            for i in range(1, window_size + 1):
                tmp_nodes.append(node + i * node_num)
            tmp_nodes.append(node)
            for i in range(window_size + 1, window_size * 2 + 1):
                tmp_nodes.append(node + i * node_num)
            for src, trg in zip(tmp_nodes[:-1], tmp_nodes[1:]):
                e_src_smooth.append(src)
                e_trg_smooth.append(trg)
    src = e_src + e_src_period + e_src_smooth
    trg = e_trg + e_trg_period + e_trg_smooth
    return src, trg


def cal_regression_metric(label, pres, unit='minute'):
    label = np.array(label)
    pres = np.array(pres)
    if unit == 'minute':
        pass
    elif unit == 'second':
        label = label * 60
        pres = pres * 60
    else:
        raise NotImplementedError
    mse = mean_squared_error(label, pres)
    rmse = np.sqrt(mean_squared_error(label, pres))
    mae = mean_absolute_error(label, pres)
    mape = mean_absolute_percentage_error(label, pres)
    print('mse: %05.6f, rmse: %05.6f, mae: %05.6f, mape: %05.6f' % (mse, rmse, mae, mape * 100))
    return mse, rmse, mae, mape


def calc_metric(pred, ground, edge_cords):
    if pred[-1] == ground[-1]:
        reach = 1
    else:
        reach = 0
    pred = set(pred)
    ground = set(ground)
    disjunction = pred & ground
    conjunction = pred | ground
    res = [len(disjunction), len(pred), len(ground), len(conjunction), reach]
    return res


def metric_out(ratios, digits=4):
    df = pd.DataFrame(ratios, columns=['dis', 'gen', 'real', 'con', 'reach'])

    reachable = df['reach'].sum() * 1.0 / df.shape[0]
    unreachable = df.shape[0] - df['reach'].sum()
    print("Reachability: {}, Unreachable: {}".format(round(reachable, 4), unreachable))

    precision = 0.0
    recall = 0.0
    f1_score = 0.0
    jaccard = 0.0
    for i in range(df.shape[0]):
        data = df.iloc[i]
        p_per = data['dis'] * 1.0 / data['gen']
        r_per = data['dis'] * 1.0 / data['real']
        if p_per < 1e-12 or r_per < 1e-12:
            f1_per = 0
        else:
            f1_per = 2 * p_per * r_per / (p_per + r_per)
        jac_per = data['dis'] * 1.0 / data['con']
        precision += p_per
        recall += r_per
        f1_score += f1_per
        jaccard += jac_per
    precision /= df.shape[0]
    recall /= df.shape[0]
    f1_score /= df.shape[0]
    jaccard /= df.shape[0]
    print("Effectiveness: {}".format([round(precision, digits), round(recall, digits), round(f1_score, digits), round(jaccard, digits)]))
    return round(precision, digits), round(recall, digits), round(f1_score, digits), round(jaccard, digits), round(reachable, digits)


def do_eval(preds, truths, edge_cords):
    print("==========Starting Evaluation==========")
    print("Path Number: {}".format(len(truths)))
    metric = []
    for pred, path in tqdm(zip(preds, truths), desc='sample num'):
        res = calc_metric(pred, path, edge_cords)
        metric.append(res)
    prec, rec, f1, jac, reach = metric_out(metric, digits=4)
    return prec, rec, f1, jac, reach


if __name__ == '__main__':
    pass
