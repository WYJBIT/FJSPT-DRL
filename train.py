from common_utils import *
from params import configs
from tqdm import tqdm
from data_utils import load_data_from_files, CaseGenerator, SD2_instance_generator, generate_map, load_map_data
from common_utils import strToSuffix, setup_seed
from FJSP_agv_env import FjspAgv
from copy import deepcopy
import os
import random
import time
import sys
from model.PPO import PPO_initialize
from model.PPO import Memory
import matplotlib.pyplot as plt

str_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))
os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id
import torch

device = torch.device(configs.device)

class Trainer:
    def __init__(self, config):

        self.n_j = config.n_j
        self.n_m = config.n_m
        self.n_a = config.n_a
        self.low = config.low
        self.high = config.high
        self.op_per_job_min = int(0.8 * self.n_m)
        self.op_per_job_max = int(1.2 * self.n_m)

        self.config = config
        self.max_updates = config.max_updates
        self.reset_env_timestep = config.reset_env_timestep
        self.validate_timestep = config.validate_timestep
        self.num_envs = config.num_envs

        if device.type == 'cuda':
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            torch.set_default_tensor_type('torch.FloatTensor')

        self.data_source = config.data_source
        self.data_name = f'{self.n_j}x{self.n_m}x{self.n_a}'

        self.vali_data_path = f'./data/valid/{self.data_source}/{self.n_j}x{self.n_m}'
        self.vali_map_path = f'./data/valid/map/{self.n_m}'

        self.model_name = f'{self.data_name}{strToSuffix(config.model_suffix)}'

        # seed
        self.seed_train = config.seed_train
        self.seed_test = config.seed_test
        setup_seed(self.seed_train)

        self.env = FjspAgv(self.n_j, self.n_m, self.n_a)
        # validation data set
        vali_data = load_data_from_files(self.vali_data_path)
        vali_map = []
        for i in range(100):
            map = load_map_data(n_m=self.n_m, idx=i+1, flag='valid')
            vali_map.append(map)
        vali_map = np.array(vali_map)

        self.vali_env = FjspAgv(self.n_j, self.n_m, self.n_a)

        self.vali_env.set_initial_data(vali_data[0], vali_data[1], vali_map)

        self.ppo = PPO_initialize()
        self.memory = Memory(gamma=config.gamma, gae_lambda=config.gae_lambda)

    def train(self):
        """
            train the model following the config
        """
        setup_seed(self.seed_train)
        self.log = []
        self.validation_log = []
        self.record = float('inf')

        # print the setting
        print("-" * 25 + "Training Setting" + "-" * 25)
        print(f"device : {device}")
        print(f"source : {self.data_source}")
        print(f"model name :{self.model_name}")
        print(f"vali data :{self.vali_data_path}")
        print("\n")
        result = []
        result_vali = []
        result_reward = []

        self.train_st = time.time()

        for i_update in tqdm(range(self.max_updates), file=sys.stdout, desc="progress", colour='blue'):
            ep_st = time.time()

            # resampling the training data
            if i_update % self.reset_env_timestep == 0:
                dataset_job_length, dataset_op_pt, dataset_map = self.sample_training_instances()
                state = self.env.set_initial_data(dataset_job_length, dataset_op_pt, dataset_map)
            else:
                state = self.env.reset()

            ep_rewards = - deepcopy(self.env.init_quality)

            while True:

                # state store
                self.memory.push(state)
                with torch.no_grad():

                    pi_envs, vals_envs= self.ppo.policy_old(fea_j=state.fea_j_tensor,  # [sz_b, N, 8]
                                                             op_mask=state.op_mask_tensor,  # [sz_b, N, N]
                                                             candidate=state.candidate_index_tensor,  # [sz_b, J]
                                                             fea_m=state.fea_m_tensor,  # [sz_b, M, 6]
                                                             mch_mask=state.mch_mask_tensor,  # [sz_b, M, M]
                                                             comp_idx=state.compete_idx_tensor,  # [sz_b, M, M, J]
                                                             dynamic_pair_mask=state.dynamic_pair_mask_tensor,  # [sz_b, J, M]
                                                             fea_pairs=state.fea_pairs_tensor,
                                                             fea_a=state.fea_a_tensor,
                                                             fea_jma=state.fea_jma_tensor)  # [sz_b, A, 6]
                # sample the action
                action_envs, action_logprob_envs = sample_action(pi_envs)  # [sz_b]

                # state transition
                state, reward, done = self.env.step(actions=action_envs.cpu().numpy())
                ep_rewards += reward
                reward = torch.from_numpy(reward).to(device)

                # collect the transition
                self.memory.done_seq.append(torch.from_numpy(done).to(device))
                self.memory.reward_seq.append(reward)
                self.memory.action_seq.append(action_envs)
                self.memory.log_probs.append(action_logprob_envs)
                self.memory.val_seq.append(vals_envs.squeeze(1))

                if done.all():
                    break

            loss, v_loss = self.ppo.update(self.memory)
            self.memory.clear_memory()

            mean_rewards_all_env = np.mean(ep_rewards)
            mean_makespan_all_env = np.mean(self.env.current_makespan)

            # save the mean rewards of all instances in current training data
            self.log.append(mean_makespan_all_env)
            self.save_log()

            # validate the trained model
            if (i_update + 1) % self.validate_timestep == 0:
                vali_result = self.validate_envs_with_various_op_nums().mean()
                if vali_result < self.record:
                    self.save_model()
                    self.record = vali_result
                self.validation_log.append(vali_result)
                self.save_validation_log()
                tqdm.write(f'The validation quality is: {vali_result} (best : {self.record})')
                result_vali.append(vali_result)

            ep_et = time.time()
            
            # print the reward, makespan, loss and training time of the current episode
            tqdm.write('Episode {}\t reward: {:.2f}\t makespan: {:.2f}\t Mean_loss: {:.8f} training time: {:.2f}'.format(i_update + 1, mean_rewards_all_env, mean_makespan_all_env, loss, ep_et - ep_st))
            result.append(mean_makespan_all_env)
            result_reward.append(mean_rewards_all_env)
            self.save_reward(result_reward)


        self.train_et = time.time()

        # log results
   
        plt.title(f"{self.n_j}x{self.n_m}, n_a={self.n_a}")
        plt.subplot(211)
        plt.plot(result,color='blue')
        plt.plot([i * 10 for i in range(len(result_vali))],result_vali, color='orange')
        plt.subplot(212)
        plt.plot(result_reward, color='red')
        plt.show()

    def save_validation_log(self):
        """
            save the results of validation
        """
        file_writing_obj1 = open(f'./train_log/{self.data_source}/' + 'valiquality_' + self.model_name + '.txt', 'w')
        file_writing_obj1.write(str(self.validation_log))
    
    def save_log(self):
        """
            save the results of validation
        """
        file_writing_obj2 = open(f'./train_log/{self.data_source}/' + 'train_' + self.model_name + '.txt', 'w')
        file_writing_obj2.write(str(self.log))
    
    def save_reward(self, reward):
        file_writing_obj3 = open(f'./train_log/{self.data_source}/' + 'reward_' + self.model_name + '.txt', 'w')
        file_writing_obj3.write(str(reward))

    def sample_training_instances(self):
        """
            sample training instances following the config, 
            the sampling process of SD1 data is imported from "songwenas12/fjsp-drl" 
        :return: new training instances
        """
        prepare_JobLength = [random.randint(self.op_per_job_min, self.op_per_job_max) for _ in range(self.n_j)]
        dataset_JobLength = []
        dataset_OpPT = []
        for i in range(self.num_envs):
            case = CaseGenerator(self.n_j, self.n_m, self.op_per_job_min, self.op_per_job_max,
                                     nums_ope=prepare_JobLength, path='./test', flag_doc=False)
            JobLength, OpPT, _ = case.get_case(i)

            dataset_JobLength.append(JobLength)
            dataset_OpPT.append(OpPT)
        dataset_Map = generate_map(self.num_envs, self.n_m, 1, 21)
        return dataset_JobLength, dataset_OpPT, dataset_Map

    def validate_envs_with_various_op_nums(self):
        """
            validate the policy using the greedy strategy
            where the validation instances have various number of operations
        :return: the makespan of the validation set
        """
        self.ppo.policy.eval()
        state = self.vali_env.reset()

        while True:

            with torch.no_grad():
                batch_idx = ~torch.from_numpy(self.vali_env.done_flag)
                pi, _ = self.ppo.policy(fea_j=state.fea_j_tensor[batch_idx],  # [sz_b, N, 8]
                                        op_mask=state.op_mask_tensor[batch_idx],
                                        candidate=state.candidate_index_tensor[batch_idx],  # [sz_b, J]
                                        fea_m=state.fea_m_tensor[batch_idx],  # [sz_b, M, 6]
                                        mch_mask=state.mch_mask_tensor[batch_idx],  # [sz_b, M, M]
                                        comp_idx=state.compete_idx_tensor[batch_idx],  # [sz_b, M, M, J]
                                        dynamic_pair_mask=state.dynamic_pair_mask_tensor[batch_idx],  # [sz_b, J, M]
                                        fea_pairs=state.fea_pairs_tensor[batch_idx],
                                        fea_a=state.fea_a_tensor[batch_idx],
                                        fea_jma=state.fea_jma_tensor[batch_idx])  # [sz_b, J, M]

            action = greedy_select_action(pi)
            state, _, done = self.vali_env.step(action.cpu().numpy())

            if done.all():
                break

        self.ppo.policy.train()
        return self.vali_env.current_makespan

    def save_model(self):
        """
            save the model
        """
        if self.config.use_attn_network:
            torch.save(self.ppo.policy.state_dict(), f'./trained_network/{self.data_source}'f'/{self.model_name}.pth')
        else:
            torch.save(self.ppo.policy.state_dict(), f'./trained_network/agv-v3-2/'f'/{self.model_name}.pth')

    def load_model(self):
        """
            load the trained model
        """
        model_path = f'./trained_network/{self.data_source}/{self.model_name}.pth'
        self.ppo.policy.load_state_dict(torch.load(model_path, map_location='cuda'))

def main():
    trainer = Trainer(configs)
    trainer.train()

if __name__ == '__main__':
    main()