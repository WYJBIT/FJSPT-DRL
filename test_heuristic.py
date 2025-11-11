from common_utils import *
from params import configs
from FJSP_agv_env import FjspAgv
from tqdm import tqdm
from data_utils import pack_data_from_config, generate_map, load_map_data
import time
import numpy as np
import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


def test_heuristic_method(data_set, heuristic, seed, n_a, map):
    """
        test one heuristic method on the given data
    :param data_set:  test data
    :param heuristic: the name of heuristic method
    :param seed: seed for testing
    :return: the test results including the makespan and time
    """
    setup_seed(seed)
    result = []

    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
        n_j = data_set[0][i].shape[0]
        n_op, n_m = data_set[1][i].shape
        env = FjspAgv(n_j=n_j, n_m=n_m, n_a=n_a)

        env.set_initial_data([data_set[0][i]], [data_set[1][i]], [map[i]])

        t1 = time.time()
        while True:
            action = heuristic_select_action(heuristic, env)

            _, _, done = env.step(np.array([action]))

            if done:
                break

        t2 = time.time()
        # tqdm.write(f'Instance {i + 1} , makespan:{-ep_reward} , time:{t2 - t1}')
        result.append([env.current_makespan[0], t2 - t1])

    return np.array(result)


def main():
    """
        test heuristic methods following the config and save the results:
        here are heuristic methods selected for comparison:

        FIFO: First in first out
        MOR(or MOPNR): Most operations remaining
        SPT: Shortest processing time
        MWKR: Most work remaining
    """
    setup_seed(configs.seed_test)
    if not os.path.exists('./test_results'):
        os.makedirs('./test_results')
    flag = 'test'
    test_data = pack_data_from_config(configs.data_source, configs.test_data, flag)
    n_a = 20

    map_set = []
    for i in range(100):
        map = load_map_data(n_m=20, idx=i+1, flag=flag)
        map_set.append(map)
    map_set = np.array(map_set)

    if len(configs.test_method) == 0:
        test_method = ['FIFO', 'MOR', 'SPT', 'MWKR']
    else:
        test_method = configs.test_method

    for i, data in enumerate(test_data):
        print("-" * 25 + "Test Heuristic Methods" + "-" * 25)
        print('Test Methods:', test_method)
        print(f"test data name: {configs.data_type}/{configs.data_source}/{data[1]}x{n_a}")
        save_direc = f'./test_results/{configs.data_source}/heuristic/{data[1]}x{n_a}'

        if not os.path.exists(save_direc):
            os.makedirs(save_direc)
        simple_save_path = save_direc + f'/result_{data[1]}x{n_a}.txt'
        file = open(simple_save_path, 'a')
        for method in test_method:
            save_path = save_direc + f'/Result_{method}_{data[1]}x{n_a}.npy'
            if (not os.path.exists(save_path)) or configs.cover_heu_flag:
                print(f"Heuristic method : {method}")
                seed = configs.seed_test

                result_5_times = []
                # test 5 times, record average makespan and time.
                for j in range(1):
                    result = test_heuristic_method(data[0], method, seed + j, n_a, map_set)
                    result_5_times.append(result)
                    print(f"the {j + 1}th makespan:", np.mean(result[:, 0]))
                result_5_times = np.array(result_5_times)
                save_result = np.mean(result_5_times, axis=0)
                print(f"testing results of {method}:")
                print(f"makespan: ", save_result[:, 0].mean())
                print(f"time: ", save_result[:, 1].mean())
                np.save(save_path, save_result)
                file.write(f'{method}: {save_result[:, 0].mean()} {save_result[:, 1].mean()} \n')
        file.close()

if __name__ == '__main__':
    main()