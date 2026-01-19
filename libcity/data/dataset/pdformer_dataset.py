import os
import numpy as np
from fastdtw import fastdtw
from tqdm import tqdm
from libcity.data.dataset import TrafficStatePointDataset
from libcity.data.utils import generate_dataloader
from tslearn.clustering import TimeSeriesKMeans, KShape


class PDFormerDataset(TrafficStatePointDataset):
    """
    1,加载原始数据并处理：_load_dyna+get_data
    2,构建邻接矩阵、DTW矩阵等图结构：_get_dtw,_calculate_adjacency,_load_rel
    3,生成训练集、验证集、测试集
    4,对每一对样本（x,y）创建批次
    """

    def __init__(self, config):
        '''
        属性解释：
        type_short_path: 控制图路径度量类型（hop：跳数，即最短路径经过的边数；  distance：权重距离）
        points_per_hour: 一小时内的时间步数量
        time_intervals: 隔多久作为一个时间步
        dtw_matrix: DTW距离矩阵，用于构造时间图
        points_per_day: 一天内的时间步数量
        cand_key_days: 用过去多少天的数据来进行候选pattern（即用过去多少天的数据进行聚类）
        s_attn_size: 每个时间注意力模块使用的时间片长度（例：值为3，说明提取的pattern是长度为3的序列，如果说3个5分钟的片段，共15分钟）
        n_cluster: 聚类的数量，也就是pattern keys的个数，最终生成的pattern keys是[n_cluster,s_attn_size,feature_dim]的张量
        cluster_max_iter: 时间序列聚类的最大迭代次数（设置较少数值是为了加快训练）
        cluster_method: 使用的时间序列聚类方法（kshape：速度快，效果一般   softdtw: 速度慢但精准）
        '''
        self.type_short_path = config.get('type_short_path', 'hop')
        super().__init__(config)
        self.cache_file_name = os.path.join('./libcity/cache/dataset_cache/', 'pdformer_point_based_{}.npz'.format(self.parameters_str))
        self.points_per_hour = 3600 // self.time_intervals
        self.dtw_matrix = self._get_dtw()
        self.points_per_day = 24 * 3600 // self.time_intervals
        self.cand_key_days = config.get("cand_key_days", 14)
        self.s_attn_size = config.get("s_attn_size", 3)
        self.n_cluster = config.get("n_cluster", 16)
        self.cluster_max_iter = config.get("cluster_max_iter", 5)
        self.cluster_method = config.get("cluster_method", "kshape")

    def _get_dtw(self):
        cache_path = './libcity/cache/dataset_cache/dtw_' + self.dataset + '.npy'
        for ind, filename in enumerate(self.data_files):
            if ind == 0:
                df = self._load_dyna(filename)
            else:
                df = np.concatenate((df, self._load_dyna(filename)), axis=0)
        if not os.path.exists(cache_path):
            data_mean = np.mean(
                [df[24 * self.points_per_hour * i: 24 * self.points_per_hour * (i + 1)]
                 for i in range(df.shape[0] // (24 * self.points_per_hour))], axis=0)
            dtw_distance = np.zeros((self.num_nodes, self.num_nodes))
            for i in tqdm(range(self.num_nodes)):
                for j in range(i, self.num_nodes):
                    dtw_distance[i][j], _ = fastdtw(data_mean[:, i, :], data_mean[:, j, :], radius=6)
            for i in range(self.num_nodes):
                for j in range(i):
                    dtw_distance[i][j] = dtw_distance[j][i]
            np.save(cache_path, dtw_distance)
        dtw_matrix = np.load(cache_path)
        self._logger.info('Load DTW matrix from {}'.format(cache_path))
        return dtw_matrix

    def _load_rel(self):
        '''
        加载图的原始邻接矩阵
        '''
        self.sd_mx = None
        super()._load_rel()
        self._logger.info('Max adj_mx value = {}'.format(self.adj_mx.max()))
        self.sh_mx = self.adj_mx.copy()  # 副本 用于后续计算跳数距离矩阵 即i到j至少需要多少跳(几条边)可达
        if self.type_short_path == 'hop':  # 如果计算跳数距离矩阵
            self.sh_mx[self.sh_mx > 0] = 1  # 所有非0值设为1，只关心是否有连接，不管距离多远
            self.sh_mx[self.sh_mx == 0] = 511  # 将无法连通的(无边的、即距离为0)设置为511，相当于一个非常大的初始值
            for i in range(self.num_nodes):
                self.sh_mx[i, i] = 0
            for k in range(self.num_nodes):
                for i in range(self.num_nodes):
                    for j in range(self.num_nodes):
                        self.sh_mx[i, j] = min(self.sh_mx[i, j], self.sh_mx[i, k] + self.sh_mx[k, j], 511)
            np.save('{}.npy'.format(self.dataset), self.sh_mx)  # sh_mx表示从i到j至少需要走几步（跳数）

    def _calculate_adjacency_matrix(self):
        '''
        对邻接矩阵做高斯核平滑，得到新的权重矩阵
        举个例子：
        原始邻接矩阵是：dist[i][j]=两个路口之间的距离，
        转换成权重矩阵后：adj[i][j]=exp(-(dist[i][j]/std)^2) ———> 距离越远，相似度越小
        '''
        self._logger.info("Start Calculate the weight by Gauss kernel(高斯平滑计算权重矩阵)!")
        self.sd_mx = self.adj_mx.copy()  # 副本 用于后续计算最短路径矩阵
        distances = self.adj_mx[~np.isinf(self.adj_mx)].flatten()  # 将所有非inf的距离值拿出来，存为一维数组distance
        std = distances.std()  # 计算标准差 用于高斯核函数标准化
        self.adj_mx = np.exp(-np.square(self.adj_mx / std))
        self.adj_mx[self.adj_mx < self.weight_adj_epsilon] = 0  # 设置阈值 剪枝处理
        if self.type_short_path == 'dist':  # 如果计算最短路径距离矩阵
            self.sd_mx[self.adj_mx == 0] = np.inf  # 被剪枝的边(权重为0的边)对应的原始距离设置为Inf，表示不可达
            for k in range(self.num_nodes):
                for i in range(self.num_nodes):
                    for j in range(self.num_nodes):
                        self.sd_mx[i, j] = min(self.sd_mx[i, j], self.sd_mx[i, k] + self.sd_mx[k, j])  # sd_mx表示节点对之间的最短路径矩阵

    def get_data(self):
        x_train, y_train, x_val, y_val, x_test, y_test = [], [], [], [], [], []
        if self.data is None:
            self.data = {}
            '''
            data: [总时间步,节点数,特征数] 通过滑窗生成一堆(x,y)
            x_train: 训练集的输入特征，形状是[样本数,输入时间步,节点数,特征数]
            y_train: 训练集的输入特征，形状是[样本数,输出时间步,节点数,输出维度]
            '''
            if self.cache_dataset and os.path.exists(self.cache_file_name):
                x_train, y_train, x_val, y_val, x_test, y_test = self._load_cache_train_val_test()
            else:
                x_train, y_train, x_val, y_val, x_test, y_test = self._generate_train_val_test()
        self.feature_dim = x_train.shape[-1]  # 取出x_train的最后一个维度 也就是每个节点的特征数
        print('!!!!!!!!!!!X_train第一个维度（特征维度）值为：', x_train.shape[0])
        print('!!!!!!!!!!!X_train第二个维度（特征维度）值为：', x_train.shape[1])
        print('!!!!!!!!!!!X_train第三个维度（特征维度）值为：', x_train.shape[2])
        print('!!!!!!!!!!!X_train最后一个维度（特征维度）值为：', x_train.shape[-1])
        self.ext_dim = self.feature_dim - self.output_dim  # 可能存在的扩展特征数

        '''归一化器'''
        self.scaler = self._get_scalar(self.scaler_type,
                                       x_train[..., :self.output_dim], y_train[..., :self.output_dim])
        self.ext_scaler = self._get_scalar(self.ext_scaler_type,
                                           x_train[..., self.output_dim:], y_train[..., self.output_dim:])
        '''归一化'''
        x_train[..., :self.output_dim] = self.scaler.transform(x_train[..., :self.output_dim])
        y_train[..., :self.output_dim] = self.scaler.transform(y_train[..., :self.output_dim])
        x_val[..., :self.output_dim] = self.scaler.transform(x_val[..., :self.output_dim])
        y_val[..., :self.output_dim] = self.scaler.transform(y_val[..., :self.output_dim])
        x_test[..., :self.output_dim] = self.scaler.transform(x_test[..., :self.output_dim])
        y_test[..., :self.output_dim] = self.scaler.transform(y_test[..., :self.output_dim])
        if self.normal_external:
            x_train[..., self.output_dim:] = self.ext_scaler.transform(x_train[..., self.output_dim:])
            y_train[..., self.output_dim:] = self.ext_scaler.transform(y_train[..., self.output_dim:])
            x_val[..., self.output_dim:] = self.ext_scaler.transform(x_val[..., self.output_dim:])
            y_val[..., self.output_dim:] = self.ext_scaler.transform(y_val[..., self.output_dim:])
            x_test[..., self.output_dim:] = self.ext_scaler.transform(x_test[..., self.output_dim:])
            y_test[..., self.output_dim:] = self.ext_scaler.transform(y_test[..., self.output_dim:])
        train_data = list(zip(x_train, y_train))
        eval_data = list(zip(x_val, y_val))
        test_data = list(zip(x_test, y_test))
        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            generate_dataloader(train_data, eval_data, test_data, self.feature_name,
                                self.batch_size, self.num_workers, pad_with_last_sample=self.pad_with_last_sample,
                                distributed=self.distributed)
        self.num_batches = len(self.train_dataloader) # 多少个batch

        '''
        pattern_key_file作用：保存聚类之后的时间模式模板
        cluster_method: 聚类方法 kshape或者softdtw
        dataset: 选择的数据集
        cand_key_days: 用多少天的数据来生成候选pattern
        s_attn_size: 每个pattern的时间长度
        n_cluster: 聚类中心数量
        cluster_max_iter: 聚类最大迭代次数
        '''
        self.pattern_key_file = os.path.join(
            './libcity/cache/dataset_cache/', 'pattern_keys_{}_{}_{}_{}_{}_{}'.format(
                self.cluster_method, self.dataset, self.cand_key_days, self.s_attn_size, self.n_cluster, self.cluster_max_iter))

        if not os.path.exists(self.pattern_key_file + '.npy'):
            cand_key_time_steps = self.cand_key_days * self.points_per_day  # 聚类用了多少时间步数=多少天*每天时间步
            '''
            1，从x_train（形状[样本数,输入时间步,节点数,特征数]）中的前cand_key_time_steps个样本中取前s_attn_size个时间步
            假设cand_key_time_steps=14天*288=4032，s_attn_size=3，取出形状[4032, 3, num_nodes=307, output_dim=1]
            注：x_train第一维是样本数，但是需要提取时间片段，这里用样本数模拟时间步，实际上等价于取前N个窗口
            2，swapaxes(1, 2)将时间和节点维度互换: [4032,3,307,1]-->[4032,307,3,1]
            3，reshape：重塑为形状[4032*307,3,1]
            '''
            pattern_cand_keys = x_train[:cand_key_time_steps, :self.s_attn_size, :, :self.output_dim].swapaxes(1, 2).reshape(-1, self.s_attn_size, self.output_dim)
            self._logger.info("------------开始聚类Clustering...----------------")
            if self.cluster_method == "kshape":
                km = KShape(n_clusters=self.n_cluster, max_iter=self.cluster_max_iter).fit(pattern_cand_keys)
            else:
                km = TimeSeriesKMeans(n_clusters=self.n_cluster, metric="softdtw", max_iter=self.cluster_max_iter).fit(pattern_cand_keys)
            self.pattern_keys = km.cluster_centers_
            np.save(self.pattern_key_file, self.pattern_keys)  # 保存聚类中心（即常见行为模式到本地）
            self._logger.info("Saved at file " + self.pattern_key_file + ".npy")
        else:
            self.pattern_keys = np.load(self.pattern_key_file + ".npy")  # 多少个聚类
            self._logger.info("Loaded file " + self.pattern_key_file + ".npy")
        return self.train_dataloader, self.eval_dataloader, self.test_dataloader

    def get_data_feature(self):
        return {"scaler": self.scaler, "adj_mx": self.adj_mx, "sd_mx": self.sd_mx, "sh_mx": self.sh_mx,
                "ext_dim": self.ext_dim, "num_nodes": self.num_nodes, "feature_dim": self.feature_dim,
                "output_dim": self.output_dim, "num_batches": self.num_batches,
                "dtw_matrix": self.dtw_matrix, "pattern_keys": self.pattern_keys}
        #
        # return {"scaler(归一化器)": self.scaler, "adj_mx(权重的空间邻接矩阵)": self.adj_mx, "sd_mx(最短路径矩阵)": self.sd_mx, "sh_mx(最短跳数矩阵)": self.sh_mx,
        #         "ext_dim(存在的扩展特征数)": self.ext_dim, "num_nodes(图节点数量)": self.num_nodes, "feature_dim(特征维度)": self.feature_dim,
        #         "output_dim(输出维度)": self.output_dim, "num_batches(批次数量)": self.num_batches,
        #         "dtw_matrix(DTW时间图矩阵)": self.dtw_matrix, "pattern_keys(聚类数量)": self.pattern_keys}
