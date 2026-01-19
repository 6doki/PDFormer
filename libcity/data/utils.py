import importlib
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import copy

from libcity.data.list_dataset import ListDataset
from libcity.data.batch import Batch


'''
举个例子说明get_dataset函数
假设配置是：config={ 'dataset_class': 'PDFormerDataset' }
执行过程等于：
from libcity.data.dataset import PDFormerDataset
dataset = PDFormerDataset(config)
'''
def get_dataset(config):
    try:
        print('使用的数据集类:',config['dataset_class'])
        return getattr(importlib.import_module('libcity.data.dataset'),  # 运行时动态导入模块
                       config['dataset_class'])(config)
    except AttributeError:
        raise AttributeError('dataset_class is not found')


def generate_dataloader(train_data, eval_data, test_data, feature_name,
                        batch_size, num_workers, pad_item=None,
                        pad_max_len=None, shuffle=True,
                        pad_with_last_sample=False, distributed=False):
    '''
    使用深度学习框架训练模型时，经常要先把数据整理成batch，再喂给模型。这就是数据加载器的作用所在
    :param train_data: 训练集
    :param eval_data: 验证集
    :param test_data: 测试集
    :param feature_name: 特征名称（供Batch类使用）
    :param batch_size: 批大小
    :param num_workers: 多线程加载数量
    :param pad_item: 用于padding占位符
    :param pad_max_len: padding最大长度限制
    :param shuffle: 是否打乱训练顺序
    :param pad_with_last_sample: 是否用最后一个样本做padding
    :param distributed: 是否用于分布式训练（多GPU）
    :return:
    '''
    if pad_with_last_sample:
        '''
        数据填充(padding)：让每个DataLoader返回的batch正好被batch_size整除。(在三个数据集上都是这个操作)
        举个例子：
        如果len(train_data)=101,batch_size=32,那最后一个batch只有5个样本，不够32个。于是他做了以下工作:
        (1) 计算需要补充多少个样本: num_padding=(batch_size - (len % batch_size)) % batch_size
        (2) 用最后一个样本train_data[-1:]复制若干次补上
        (3) 最后合并成一个完整的数据集
        '''
        num_padding = (batch_size - (len(train_data) % batch_size)) % batch_size
        data_padding = np.repeat(train_data[-1:], num_padding, axis=0)
        train_data = np.concatenate([train_data, data_padding], axis=0)
        num_padding = (batch_size - (len(eval_data) % batch_size)) % batch_size
        data_padding = np.repeat(eval_data[-1:], num_padding, axis=0)
        eval_data = np.concatenate([eval_data, data_padding], axis=0)
        num_padding = (batch_size - (len(test_data) % batch_size)) % batch_size
        data_padding = np.repeat(test_data[-1:], num_padding, axis=0)
        test_data = np.concatenate([test_data, data_padding], axis=0)
    train_dataset = ListDataset(train_data)
    eval_dataset = ListDataset(eval_data)
    test_dataset = ListDataset(test_data)

    '''
    如果在多卡训练下(distributed=True),就用PyTorch自带的DistributedSampler
    作用是把每一张GPU负责加载自己那部分数据，避免重复
    '''
    train_sampler = None
    eval_sampler = None
    if distributed:
        train_sampler = DistributedSampler(train_dataset)
        eval_sampler = DistributedSampler(eval_dataset)

    '''
    组批函数:用于处理从Dataset中取出的每个样本
    (1) 创建一个Batch实例
    (2) 每个item追加进Batch
    (3) 进行长度对齐
    (4) 返回一个标准的Batch，供模型使用
    '''
    def collator(indices):
        batch = Batch(feature_name, pad_item, pad_max_len)
        for item in indices:
            batch.append(copy.deepcopy(item))
        batch.padding()
        return batch
    '''
    生成三个数据加载器
    '''
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=batch_size,
                                  num_workers=num_workers, collate_fn=collator,
                                  shuffle=shuffle and train_sampler is None, sampler=train_sampler)
    eval_dataloader = DataLoader(dataset=eval_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=shuffle and eval_sampler is None, sampler=eval_sampler)
    test_dataloader = DataLoader(dataset=test_dataset, batch_size=batch_size,
                                 num_workers=num_workers, collate_fn=collator,
                                 shuffle=False)
    return train_dataloader, eval_dataloader, test_dataloader
