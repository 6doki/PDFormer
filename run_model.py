import os
import argparse

from libcity.pipeline import run_model
from libcity.utils import general_arguments, str2bool, str2float

"动态添加通用参数，支持5种参数类型：int/bool/str/float/list of int"
def add_other_args(parser):
    for arg in general_arguments:
        if general_arguments[arg] == 'int':
            parser.add_argument('--{}'.format(arg), type=int, default=None)
        elif general_arguments[arg] == 'bool':
            parser.add_argument('--{}'.format(arg),
                                type=str2bool, default=None)
        elif general_arguments[arg] == 'str':
            parser.add_argument('--{}'.format(arg),
                                type=str, default=None)
        elif general_arguments[arg] == 'float':
            parser.add_argument('--{}'.format(arg),
                                type=str2float, default=None)
        elif general_arguments[arg] == 'list of int':
            parser.add_argument('--{}'.format(arg), nargs='+',
                                type=int, default=None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()  # 参数初始化
    parser.add_argument('--task', type=str,
                        default='traffic_state_pred', help='the name of task')  # 任务类型：交通状态预测
    parser.add_argument('--model', type=str,
                        default='GRU', help='the name of model')  # 模型名称：GRU
    parser.add_argument('--dataset', type=str,
                        default='METR_LA', help='the name of dataset')  # 数据集
    parser.add_argument('--config_file', type=str,
                        default=None, help='the file name of config file')  # 外部配置文件路径
    parser.add_argument('--saved_model', type=str2bool,
                        default=True, help='whether save the trained model')  # 是否保存训练好的模型
    parser.add_argument('--train', type=str2bool, default=False,
                        help='whether re-train model if the model is \
                             trained before')  # 是否进行训练
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument('--exp_id', type=str,
                        default=None, help='id of experiment')  # 实验ID：用于区分不同实验
    add_other_args(parser) 
    args = parser.parse_args()  # 解析参数
    dict_args = vars(args)
    other_args = {key: val for key, val in dict_args.items() if key not in [
        'task', 'model', 'dataset', 'config_file', 'saved_model', 'train'] and
        val is not None}
    if args.gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(map(str, args.gpu_id))
    run_model(task=args.task, model_name=args.model, dataset_name=args.dataset,
              config_file=args.config_file, saved_model=args.saved_model,
              train=args.train, other_args=other_args)  # 程序入口
