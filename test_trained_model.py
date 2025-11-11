import time
import os
from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import load_map_data, pack_data_from_config
from model.PPO import PPO_initialize
from common_utils import setup_seed
from FJSP_agv_env import FjspAgv

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)

ppo = PPO_initialize()
test_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))

def test_sampling_strategy(data_set, map, model_path, sample_times, seed, n_a):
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


def test_greedy_strategy(data_set, map, model_path, seed, n_a):
    """
        test the model on the given data using the greedy strategy
    :param data_set: test data
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """

    test_result_list = []

    setup_seed(seed)
    ppo.policy.load_state_dict(torch.load(model_path, map_location='cuda'))
    ppo.policy.eval()

    n_j = data_set[0][0].shape[0]
    n_op, n_m = data_set[1][0].shape
    env = FjspAgv(n_j=n_j, n_m=n_m, n_a=n_a)

    for i in tqdm(range(len(data_set[0])), file=sys.stdout, desc="progress", colour='blue'):

        state = env.set_initial_data([data_set[0][i]], [data_set[1][i]], [map[i]])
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
    # setup_seed(config.seed_test)

    # collect the path of test models
    n_a = 10
    
    test_model = "./trained_network/agv-v3/20x10x10.pth"

    print("-" * 25 + "Test Learned Model" + "-" * 25)
    print(f"Model name : {test_model}")
    print("Test mode: Greedy")
    
    result_record = []
    # Greedy mode, test 5 times, record average time.

    test_data = pack_data_from_config(configs.data_source, configs.test_data, flag='test')
    test_map = []
    for i in range(100):
        map = load_map_data(n_m=10, idx=i+1)
        test_map.append(map)
    test_map = np.array(test_map)

    for data in test_data:
        save_direc = f'./test_results/{configs.data_source}/model_20x10x10'
        if not os.path.exists(save_direc):
            os.makedirs(save_direc)
        save_path = save_direc + f'/Result_{data[1]}x{n_a}_full.txt'      
        print(f"test data name: {configs.data_type}/{configs.data_source}/{data[1]}x{n_a}")
        # result_sampling = test_sampling_strategy(data[0], test_map, test_model, seed=config.seed_test, n_a=n_a, sample_times=30)
        for j in range(1):
            result = test_greedy_strategy(data[0], test_map, test_model, seed=config.seed_test+j, n_a=n_a)
            result_record.append(result)
        
    result_record = np.array(result_record).reshape(-1, 2)

    print("testing results:")
    print(f"makespan(greedy): ", result_record[:, 0].mean())
    print(f"time(greedy): ", result_record[:, 1].mean())
    # print(f"makespan(sampling): ", result_sampling[:, 0].mean())
    # print(f"time(sampling): ", result_sampling[:, 1].mean())
    file = open(save_path, 'w')
    # file.write(f'Greedy: {result_record[:, 0].mean()} {result_record[:, 1].mean()}\n')
    for i in range(len(result_record[:, 0])):
        file.write(str(result_record[i, 0]))
        file.write("\n")
    # file.write(f'Sampling: {result_sampling[:, 0].mean()} {result_sampling[:, 1].mean()}\n')
    file.close()

if __name__ == '__main__':
    main(configs, False)
