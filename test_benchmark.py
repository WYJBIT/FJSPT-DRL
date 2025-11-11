import time
import os
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import pack_benchmark_data, load_map_data, generate_map
from model.PPO import PPO_initialize
from common_utils import setup_seed
from FJSP_agv_env import FjspAgv

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)

ppo = PPO_initialize()
test_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))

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
        n_a = int(1.2 * n_m)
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

def test_sampling_strategy(data_set, map, model_path, sample_times, seed, coff):
    """
        test the model on the given data using the sampling strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """
    setup_seed(seed)
    test_result_list = []
    ppo.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
    ppo.policy.eval()

    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    n_a = int(n_m * coff)
    env = FjspAgv(n_j, n_m, n_a)

    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):
        # copy the testing environment
        JobLength_dataset = np.tile(np.expand_dims(data_set[0][i], axis=0), (sample_times, 1))
        OpPT_dataset = np.tile(np.expand_dims(data_set[1][i], axis=0), (sample_times, 1, 1))
        map_set = np.tile(np.expand_dims(map[i], axis=0), (sample_times, 1, 1))
        state = env.set_initial_data(JobLength_dataset, OpPT_dataset, map_set)
        t1 = time.time()
        while True:

            with torch.no_grad():
                pi, _ = ppo.policy(fea_j=state.fea_j_tensor,  # [1, N, 8]
                                   op_mask=state.op_mask_tensor,  # [1, N, N]
                                   candidate=state.candidate_index_tensor,  # [1, J]
                                   fea_m=state.fea_m_tensor,  # [1, M, 6]
                                   mch_mask=state.mch_mask_tensor,  # [1, M, M]
                                   comp_idx=state.compete_idx_tensor,  # [1, M, M, J]
                                   dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                   fea_pairs=state.fea_pairs_tensor,
                                   fea_a=state.fea_a_tensor,
                                   fea_jma=state.fea_jma_tensor)  # [1, J, M]

            action_envs, _ = sample_action(pi)
            state, _, done = env.step(action_envs.cpu().numpy())
            if done.all():
                break

        t2 = time.time()
        best_makespan = np.min(env.current_makespan)
        test_result_list.append([best_makespan, t2 - t1])

    return np.array(test_result_list)

def test_greedy_strategy(data_set, map, model_path, seed, coff):
    """
        test the model on the given data using the greedy strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """

    test_result_list = []

    setup_seed(seed)
    print(model_path)
    ppo.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
    ppo.policy.eval()

    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    # n_a = random.randint(int(0.8 * n_m), int(1.2 * n_m))
    n_a = int(n_m * coff)
    env = FjspAgv(n_j=n_j, n_m=n_m, n_a=n_a)

    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):

        state = env.set_initial_data([data_set[0][i]], [data_set[1][i]], map)
        t1 = time.time()
        while True:

            with torch.no_grad():
                pi, _ = ppo.policy(fea_j=state.fea_j_tensor,  # [1, N, 8]
                                   op_mask=state.op_mask_tensor,  # [1, N, N]
                                   candidate=state.candidate_index_tensor,  # [1, J]
                                   fea_m=state.fea_m_tensor,  # [1, M, 6]
                                   mch_mask=state.mch_mask_tensor,  # [1, M, M]
                                   comp_idx=state.compete_idx_tensor,  # [1, M, M, J]
                                   dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                                   fea_pairs=state.fea_pairs_tensor,
                                   fea_a=state.fea_a_tensor,
                                   fea_jma=state.fea_jma_tensor)  # [1, J, M]

            action = greedy_select_action(pi)
            # action, _ = sample_action(pi)
            state, reward, done = env.step(actions=action.cpu().numpy())
            if done:
                break
        t2 = time.time()
        test_result_list.append([env.current_makespan[0], t2 - t1])

    return np.array(test_result_list)

def main(config, flag_sample):
    """
        test the trained model following the config and save the results
    :param flag_sample: whether using the sampling strategy
    """
    setup_seed(config.seed_test + 30)
    method = 'drl'
    # collect the path of test models
    test_model = "./trained_network/agv-v3/10x5x5.pth"
    test_method = ['FIFO', 'MOR', 'SPT', 'MWKR']
    n_a = 2

    if not os.path.exists(f'./test_results/benchmark'):
        os.makedirs(f'./test_results/benchmark')

    save_dirc = f'./test_results/benchmark'

    if method == 'drl':
        print("-" * 25 + "Test Learned Model" + "-" * 25)
        print(f"Model name : {test_model}")
        print("Test mode: Greedy")
        file_path = save_dirc + f'/results_10x5x5.txt'
    elif method == 'heu':
        print("-" * 25 + "Test Heuristic Method" + "-" * 25)
        file_path = save_dirc + f'/results_heu_m.txt'
    result_record = []
    sampling_record = []
    # Greedy mode, test 5 times, record average time.
    coff = [1.0, 0.8, 1.2]

    for idx in range(10):
        test_data, test_map = pack_benchmark_data(idx)
        print(f"test data name: {test_data[0][1]}")  
        if method == 'drl':
            result = 0
            result_sampling = 0
            for k in range(3):
                for j in range(1):   
                    result += test_greedy_strategy(test_data[0][0], test_map, test_model, 100, coff[k])
                result_sampling += test_sampling_strategy(test_data[0][0], test_map, test_model, seed=config.seed_test, sample_times=50, coff=coff[k])
            sampling_record.append(result_sampling / 3)
            result_record.append(result / 3)
            # result /= 1
        elif method == 'heu':
            result = []
            for m in test_method:
                result.append(test_heuristic_method(test_data[0][0], m, idx, 2, test_map))
            result_record.append(result)  
    result_record = np.array(result_record)
    sampling_record = np.array(sampling_record)

    file = open(file_path, 'a')
    for i in range(len(result_record)):
        if method == 'drl':
            print(f"testing results of instance {i+1}:")
            print(f"makespan(greedy): ", result_record[i, 0, 0])
            print(f"makespan(sampling): ", sampling_record[i, 0, 0])
            print(f"time(greedy): ", result_record[i, 0, 1])
            print(f"time(sampling): ", sampling_record[i, 0, 1])
            file.write(f'instance: {i+1}, makespan: {result_record[i, 0, 0]}, time: {result_record[i, 0, 1]}\n')
        elif method == 'heu':
            print('\n')
            print(f"testing results of instance {i+1}:")
            file.write(f'instance: {i+1}\n')
            for j, m in enumerate(test_method):
                print(f"makespan({m}): ", result_record[i, j, 0, 0])
                print(f"time({m}):", result_record[i, j, 0, 1])
                file.write(f'method: {m}, makespan: {result_record[i, j, 0, 0]}, time: {result_record[i, j, 0, 1]}\n')

if __name__ == '__main__':
    main(configs, False)
