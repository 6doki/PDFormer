import importlib
import logging
import datetime
import os
import sys
import numpy as np


def get_executor(config, model):
    '''
    动态从 libcity.executor 模块中加载配置文件中指定名称的执行器类（config['executor']），并实例化
    '''
    print("-----------进入get_executor---------------")
    try:
        return getattr(importlib.import_module('libcity.executor'),
                       config['executor'])(config, model)
    except AttributeError:
        raise AttributeError('executor is not found')
    print("-----------退出get_executor---------------")

def get_model(config, data_feature):
    '''
    根据任务类型（如交通状态预测）从指定模块 libcity.model.traffic_flow_prediction 中加载模型类
    '''
    print("进入 get_model.........")
    print("任务类型:", config.get('task'))
    print("模型名称:", config.get('model'))
    if config['task'] == 'traffic_state_pred':
        try:
            module = importlib.import_module('libcity.model.traffic_flow_prediction')
            print("模块内容:", dir(module))  # 打印模块中的所有对象
            print(f"模型名原始值: {config['model']}")
            print(f"模型名字符长度: {len(config['model'])}")
            print(f"模型名是否等于'PDFormer': {config['model'] == 'PDFormer'}")
            model_class = getattr(module, config['model'])  # 模型类
            return model_class(config, data_feature)  # 模型类实例化

            # print(config['model'])  # PDFormer
            # return getattr(importlib.import_module('libcity.model.traffic_flow_prediction'),
            #                config['model'])(config, data_feature)
            # print('get model successfully!!!')
        except AttributeError as e:
            print('找不到模型类！！！')
            # raise AttributeError('model is not found')
            raise AttributeError(f"model class '{config['model']}' is not found") from e
        try:
            print('--- 调试信息 ---')
            print('data_feature keys:', data_feature.keys())
            print('sh_mx:', data_feature.get('sh_mx'))
            print('--- 调试结束 ---')
            return model_class(config, data_feature)
        except AttributeError as e:
            print('模型初始化失败！！！')
            raise RuntimeError(f"model '{config['model']}' initialization failed: {e}") from e
    else:
        print('任务出现异常！！！')
        raise AttributeError('task is not found')


def get_evaluator(config):
    '''
     动态导入并实例化评估器类（如 MAE、RMSE 评估指标类）
    '''
    try:
        return getattr(importlib.import_module('libcity.evaluator'),
                       config['evaluator'])(config)
    except AttributeError:
        raise AttributeError('evaluator is not found')


def get_logger(config, name=None):
    log_dir = './libcity/log'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    log_filename = '{}-{}-{}-{}.log'.format(config['exp_id'], config['model'], config['dataset'], get_local_time())  # 日志命名规则
    logfilepath = os.path.join(log_dir, log_filename)  # 保存路径：.../libcity/xxx.log

    logger = logging.getLogger(name)

    log_level = config.get('log_level', 'INFO')

    '''日志等级'''
    if log_level.lower() == 'info':
        level = logging.INFO
    elif log_level.lower() == 'debug':
        level = logging.DEBUG
    elif log_level.lower() == 'error':
        level = logging.ERROR
    elif log_level.lower() == 'warning':
        level = logging.WARNING
    elif log_level.lower() == 'critical':
        level = logging.CRITICAL
    else:
        level = logging.INFO

    logger.setLevel(level)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(logfilepath)
    file_handler.setFormatter(formatter)

    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info('Log directory: %s', log_dir)
    return logger


def get_local_time():
    '''
    获取当前时间并将其格式化
    '''
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')
    return cur


def ensure_dir(dir_path):
    '''
    检查文件是否存在
    '''
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


def trans_naming_rule(origin, origin_rule, target_rule):
    '''
    命名规则从upper_camel_case变换为under_score_rule
    '''
    target = ''
    if origin_rule == 'upper_camel_case' and target_rule == 'under_score_rule':
        for i, c in enumerate(origin):
            if i == 0:
                target = c.lower()
            else:
                target += '_' + c.lower() if c.isupper() else c
        return target
    else:
        raise NotImplementedError(
            'trans naming rule only support from upper_camel_case to \
                under_score_rule')


def preprocess_data(data, config):
    train_rate = config.get('train_rate', 0.7)
    eval_rate = config.get('eval_rate', 0.1)

    input_window = config.get('input_window', 12)
    output_window = config.get('output_window', 3)

    x, y = [], []
    for i in range(len(data) - input_window - output_window):
        a = data[i: i + input_window + output_window]
        x.append(a[0: input_window])
        y.append(a[input_window: input_window + output_window])
    x = np.array(x)
    y = np.array(y)

    train_size = int(x.shape[0] * (train_rate + eval_rate))
    trainx = x[:train_size]
    trainy = y[:train_size]
    testx = x[train_size:x.shape[0]]
    testy = y[train_size:x.shape[0]]
    return trainx, trainy, testx, testy
