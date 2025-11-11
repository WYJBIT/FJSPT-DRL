from data_utils import *
from GA_models.GATester import *
from params import configs
import numpy as np
from tqdm import tqdm
import time

if __name__ == '__main__':

    test_data = pack_data_from_config(configs.data_source, configs.test_data)

    data = test_data[0][0]

    n_a = [6, 6, 8, 8, 4, 15, 5, 10, 10, 15]
    # n_a = 5
    pt = './test_results/IGA-2/20x10x10/'
    if not os.path.exists(pt):
        os.makedirs(pt)
    file = open(pt + 'result.txt', 'a')
    
    map_set = []
    for i in range(100):
        map = load_map_data(n_m=5, idx=i+1)
        map_set.append(map)
    map_set = np.array(map_set)

    result = []
    # 20x5x5 从94开始
    print(f'start_time: {time.ctime()}')
    print(f'test_data: {configs.data_source}:{configs.test_data}x{n_a}')
    for idx in tqdm(range(0, 20), file=sys.stdout, desc="progress", colour='blue'):       
        # parameters = parser_from_case(data[1][idx], map_set[idx], data[0][idx], n_a)
        bench_data, test_map = pack_benchmark_data(idx % 10)
        if idx < 10:
            parameters = parser_from_case(bench_data[0][0][1][0], np.array(test_map[0]), bench_data[0][0][0][0], int(0.8 * n_a[idx % 10]))
        else:
            parameters = parser_from_case(bench_data[0][0][1][0], np.array(test_map[0]), bench_data[0][0][0][0], int(1.2 * n_a[idx % 10]))
        makespan, time = GAtest(parameters, False)
        result.append([makespan, time])
        print(f'Instance: {idx}, makespan: {makespan}, time: {time}')
        # file.write(f'{makespan} {time}\n')
    result = np.array(result)
    print(f'average_makespan: {result[:, 0].mean()}')
    print(f'time: {result[:, 1].mean()}')
    file.close()