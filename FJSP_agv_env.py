import numpy as np
import torch
import numpy.ma as ma
import copy
import sys
from params import configs

class EnvState:
    '''
        存储原始状态信息, 将其转化为tensor, 用来输入到网络
    '''
    fea_j_tensor: torch.Tensor = None  # [E, N, 10]
    op_mask_tensor: torch.Tensor = None  # [E, N, 3]
    fea_m_tensor: torch.Tensor = None  # [E, M, 8]
    mch_mask_tensor: torch.Tensor = None  # [E, M, M]
    dynamic_pair_mask_tensor: torch.Tensor = None  # [E, J, M]
    # 对机器的竞争进行建模
    compete_idx_tensor: torch.Tensor = None  # [E, M, M, J]
    candidate_index_tensor: torch.Tensor = None  # [E, J]
    fea_pairs_tensor: torch.Tensor = None  # [E, J, M, 8]
    fea_a_tensor: torch.Tensor = None  # [E, A, 6]
    fea_jma_tensor: torch.Tensor = None # [E, J, M, A, 3]

    device = torch.device(configs.device)

    def update(self, fea_j, op_mask, fea_m, mch_mask, 
               dynamic_pair_mask, compete_idx, candidate_index,
               fea_pairs, fea_a, fea_jma):
        device = self.device
        self.fea_j_tensor = torch.from_numpy(np.copy(fea_j)).float().to(device)
        self.fea_m_tensor = torch.from_numpy(np.copy(fea_m)).float().to(device)
        self.fea_a_tensor = torch.from_numpy(np.copy(fea_a)).float().to(device)
        self.fea_pairs_tensor = torch.from_numpy(np.copy(fea_pairs)).float().to(device)
        self.fea_jma_tensor = torch.from_numpy(np.copy(fea_jma)).float().to(device)
        
        self.op_mask_tensor = torch.from_numpy(np.copy(op_mask)).float().to(device)
        self.mch_mask_tensor = torch.from_numpy(np.copy(mch_mask)).float().to(device)
        self.candidate_index_tensor = torch.from_numpy(np.copy(candidate_index)).float().to(device)
        self.compete_idx_tensor = torch.from_numpy(np.copy(compete_idx)).float().to(device)
        self.dynamic_pair_mask_tensor = torch.from_numpy(np.copy(dynamic_pair_mask)).long().to(device)

class FjspAgv:
    def __init__(self, n_j, n_m, n_a):
        # 环境变量初始化, 适用于每个环境具有不同的操作数
        self.number_of_jobs = n_j
        self.number_of_machines = n_m
        self.number_of_agvs = n_a

        self.old_state = EnvState()  # 记录环境初始的状态

        self.op_fea_dim = 10
        self.mch_fea_dim = 8
        self.pair_fea_dim = 8
        self.agv_fea_dim = 3

    def set_initial_data(self, job_length_list, op_process_time_list, transport_time_list):
        '''
            根据实例设置环境初始状态
            job_length_list: list, shape: [E, J]
            op_process_time_list: list, shape: [E, ~, M] *每个实例具有不同的操作数
            transport_time_list: list, shape: [E, M+1, M+1]
        '''
        
        self.job_length = np.array(job_length_list)
        self.transport_time = np.array(transport_time_list)
        self.true_transport_time = np.copy(self.transport_time)

        self.number_of_envs = len(job_length_list)
        # 不同环境具有不同的操作数 [E]
        self.env_number_of_ops = [len(op_process_time_list[k]) for k in range(self.number_of_envs)]
        self.env_number_of_ops = np.array(self.env_number_of_ops)
        self.max_number_of_ops = np.max(self.env_number_of_ops)

        # 不同环境的操作数进行补齐 [E, N_max, M]
        self.op_process_time = np.array([np.pad(op_process_time_list[k],
                                      ((0, self.max_number_of_ops - self.env_number_of_ops[k]),
                                       (0, 0)),
                                      'constant', constant_values=0)
                               for k in range(self.number_of_envs)]).astype(np.float64)
        # print("op_pt=",self.op_process_time)
        # print("trans_pt=",self.true_transport_time)

        self.virtual_job_length = np.copy(self.job_length)
        self.virtual_job_length[:, -1] += self.max_number_of_ops - self.env_number_of_ops

        self.process_time_low = np.min(self.op_process_time)  # [E, N]
        self.process_time_high = np.max(self.op_process_time)

        # true变量记录原始数据
        self.true_op_process_time = np.copy(self.op_process_time)
        # print(self.true_op_process_time)

        # 操作时间归一化
        self.op_process_time = (self.op_process_time - self.process_time_low) / (self.process_time_high - self.process_time_low + 1e-8)
        self.transport_time = (self.transport_time - np.min(self.transport_time.reshape(self.number_of_envs, -1))) / (self.process_time_high - self.process_time_low + 1e-8)

        # 机器和操作的相容性
        self.process_relation = (self.op_process_time != 0)  # [E, N, M]
        self.reverse_process_relation = ~self.process_relation  # [E, N, M]

        # 某个操作可以在多少个机器上加工
        self.compatible_op = np.sum(self.process_relation, 2)  # [E, N]
        # 某台机器可以加工多少个操作
        self.compatible_mch = np.sum(self.process_relation, 1)  # [E, M]

        self.unmasked_op_process_time = np.copy(self.op_process_time)

        # 不同环境中每个job的第一个和最后一个op的索引 [E, J]
        head_op_id = np.zeros((self.number_of_envs, 1))
        self.job_first_op_id = np.concatenate([head_op_id, np.cumsum(self.job_length, axis=1)[:, :-1]], axis=1).astype(
            'int')
        self.job_last_op_id = self.job_first_op_id + self.job_length - 1
        self.job_last_op_id[:, -1] = self.env_number_of_ops - 1  # 保证最后一个job的最后一个操作索引正确（在一些情况下冗余）

        self.initial_vars()

        # 设置静态变量
        self.multi_env_mch_diag = np.tile(np.expand_dims(np.eye(self.number_of_machines, dtype=bool), axis=0),
                                          (self.number_of_envs, 1, 1))
        self.env_job_idx = np.arange(self.number_of_envs).repeat(self.number_of_jobs).reshape(self.number_of_envs, self.number_of_jobs)
        self.mask_dummy_node = np.full(shape=[self.number_of_envs, self.max_number_of_ops],
                                       fill_value=False, dtype=bool)

        cols = np.arange(self.max_number_of_ops)
        self.mask_dummy_node[cols >= self.env_number_of_ops[:, None]] = True

        a = self.mask_dummy_node[:, :, np.newaxis]
        self.dummy_mask_fea_j = np.tile(a, (1, 1, self.op_fea_dim))
        self.flag_exist_dummy_node = ~(self.env_number_of_ops == self.max_number_of_ops).all()

        # 操作掩码 [E, N_m]
        self.op_mask = np.full(shape=(self.number_of_envs, self.max_number_of_ops, 3),
                               fill_value=0, dtype=np.float32)
        self.op_mask[self.env_job_idx, self.job_first_op_id, 0] = 1
        self.op_mask[self.env_job_idx, self.job_last_op_id, 2] = 1

        self.op_process_time = ma.array(self.op_process_time, mask=self.reverse_process_relation)
        
        # 操作特征构建
        self.op_mean_process_time = np.mean(self.op_process_time, axis=2).data  # fea_j: 2, shape: [E, N_m]
        self.op_min_process_time = np.min(self.op_process_time, axis=-1).data  # fea_j: 1, shape: [E, N_m]
        self.op_max_process_time = np.max(self.op_process_time, axis=-1).data
        self.process_time_span = self.op_max_process_time - self.op_min_process_time  # fea_j: 3, shape: [E, N_m]

        self.op_complete_time_low = copy.deepcopy(self.op_min_process_time)  # fea_j: 5, shape: [E, N_m]
        for e in range(self.number_of_envs):
            for j in range(self.number_of_jobs):
                self.op_complete_time_low[e][self.job_first_op_id[e][j]:self.job_last_op_id[e][j] + 1] = np.cumsum(
                    self.op_complete_time_low[e][self.job_first_op_id[e][j]:self.job_last_op_id[e][j] + 1])

        self.op_match_job_left_op_nums = np.array([np.repeat(self.job_length[e],
                                                             repeats=self.virtual_job_length[e])
                                                   for e in range(self.number_of_envs)])  # fea_j: 7,shape: [E, N_m]

        self.job_remain_work = []
        for e in range(self.number_of_envs):
            self.job_remain_work.append(
                [np.sum(self.op_mean_process_time[e][self.job_first_op_id[e][j]:self.job_last_op_id[e][j] + 1])
                 for j in range(self.number_of_jobs)])  # [E, j]

        self.op_match_job_remain_work = np.array([np.repeat(self.job_remain_work[e], repeats=self.virtual_job_length[e])
                                                  for e in range(self.number_of_envs)])  # fea_j: 8, shape: [E, N_m]

        self.construct_op_features()

        # 机器竞争关系构建
        self.candidate_process_time = np.array([self.unmasked_op_process_time[e][self.candidate[e]] for e in range(self.number_of_envs)])
        self.dynamic_pair_mask = (self.candidate_process_time == 0)
        self.candidate_process_relation = np.copy(self.dynamic_pair_mask)
        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)
        
        # 机器掩码
        self.mch_mask = self.logic_operator(self.remain_process_relation).sum(axis=-1).astype(bool)
        self.delete_mask_fea_m = np.tile(~(np.sum(self.mch_mask, keepdims=True, axis=-1).astype(bool)),
                                         (1, 1, self.mch_fea_dim))
        self.mch_mask[self.multi_env_mch_diag] = 1

        # 机器特征构建
        self.mch_min_process_time = np.min(self.op_process_time, axis=1).data  # fea_m: 1, shape: [E, M]
        self.mch_mean_process_time = np.mean(self.op_process_time, axis=1).filled(0)  # fea_m: 2, shape: [E, M]
        self.mch_available_op_nums = np.copy(self.compatible_mch)
        self.mch_current_available_op_nums = np.copy(self.compatible_mch)  # fea_m: 3, shape: [E, M]
        self.mch_current_available_jc_nums = np.sum(~self.candidate_process_relation, axis=1)  # fea_m: 4, shape: [E, M]

        self.construct_mch_features()

        # 小车特征构建
        max_process_time = np.max(self.true_op_process_time.reshape(self.number_of_envs, -1), axis=-1)
        min_process_time = np.min(self.true_op_process_time.reshape(self.number_of_envs, -1), axis=-1)
        max_trans_time = np.max(self.true_transport_time.reshape(self.number_of_envs, -1), axis=-1)
        min_trans_time = np.min(self.true_transport_time.reshape(self.number_of_envs, -1), axis=-1)
        self.trans_process_proportion = (max_process_time - min_process_time) / (max_trans_time - min_trans_time) # [E, A], fea_a: 6
        self.trans_process_proportion = np.repeat(self.trans_process_proportion, self.number_of_agvs).reshape(self.number_of_envs, self.number_of_agvs)
        self.construct_agv_features()

        # 操作-机器对特征构建
        self.construct_pair_features()

        # 动作特征构建
        self.consrutct_jma_features()

        # 奖励函数，待修改
        self.init_quality = np.max(self.op_complete_time_low, axis=1)
        self.max_endTime = self.init_quality

        # 状态变量更新
        self.old_state.update(self.fea_j, self.op_mask,
                              self.fea_m, self.mch_mask,
                              self.dynamic_pair_mask, self.comp_idx, self.candidate,
                              self.fea_pairs, self.fea_a, self.fea_jma)
        
        # 记录初始状态信息
        self.old_op_mask = np.copy(self.op_mask)
        self.old_mch_mask = np.copy(self.mch_mask)
        self.old_op_complete_time_low = np.copy(self.op_complete_time_low)
        self.old_op_match_job_left_op_nums = np.copy(self.op_match_job_left_op_nums)
        self.old_op_match_job_remain_work = np.copy(self.op_match_job_remain_work)
        self.old_init_quality = np.copy(self.init_quality)
        self.old_candidate_process_time = np.copy(self.candidate_process_time)
        self.old_candidate_process_relation = np.copy(self.candidate_process_relation)
        self.old_mch_current_available_op_nums = np.copy(self.mch_current_available_op_nums)
        self.old_mch_current_available_jc_nums = np.copy(self.mch_current_available_jc_nums)
        # state
        self.state = copy.deepcopy(self.old_state)
        return self.state

    def reset(self):
        self.initial_vars()
        self.op_mask = np.copy(self.old_op_mask)
        self.mch_mask = np.copy(self.old_mch_mask)
        self.op_complete_time_low = np.copy(self.old_op_complete_time_low)
        self.op_match_job_left_op_nums = np.copy(self.old_op_match_job_left_op_nums)
        self.op_match_job_remain_work = np.copy(self.old_op_match_job_remain_work)
        self.init_quality = np.copy(self.old_init_quality)
        self.max_endTime = self.init_quality
        self.candidate_process_time = np.copy(self.old_candidate_process_time)
        self.candidate_process_relation = np.copy(self.old_candidate_process_relation)
        self.mch_current_available_op_nums = np.copy(self.old_mch_current_available_op_nums)
        self.mch_current_available_jc_nums = np.copy(self.old_mch_current_available_jc_nums)
        # state
        self.state = copy.deepcopy(self.old_state)
        return self.state

    def step(self, actions):
        '''
            actions: (操作-机器对，小车), shape: [E, 2]
        '''
        self.incomplete_env_idx = np.where(self.done_flag == 0)[0]
        self.number_of_incomplete_envs = int(self.number_of_envs - np.sum(self.done_flag))

        chosen_job = (actions // (self.number_of_machines * self.number_of_agvs)).astype(np.int)
        chosen_mch = ((actions // self.number_of_agvs) % self.number_of_machines).astype(np.int)
        chosen_agv = (actions % self.number_of_agvs).astype(np.int)
        chosen_op = self.candidate[self.incomplete_env_idx, chosen_job].astype(np.int)

        if (self.reverse_process_relation[self.incomplete_env_idx, chosen_op, chosen_mch]).any():
            print(
                f'FJSP_Env.py Error from choosing action: Op {chosen_op} can\'t be processed by Mch {chosen_mch}')
            sys.exit()
        
        self.step_count += 1

        # 更新候选操作
        candidate_add_flag = (chosen_op != self.job_last_op_id[self.incomplete_env_idx, chosen_job])
        self.candidate[self.incomplete_env_idx, chosen_job] += candidate_add_flag
        self.mask[self.incomplete_env_idx, chosen_job] = (1 - candidate_add_flag)

        self.mch_queue[self.incomplete_env_idx, chosen_mch, self.mch_queue_len[self.incomplete_env_idx, chosen_mch]] = chosen_op
        self.mch_queue_len[self.incomplete_env_idx, chosen_mch] += 1

        # 计算总的运输时间: no_load_time + load_time
        no_load_time = np.zeros((self.number_of_envs))
        load_time = np.zeros((self.number_of_envs))
        true_no_load_time = np.zeros((self.number_of_envs))
        true_load_time = np.zeros((self.number_of_envs))
        # print(self.transport_time)
        for i, e in enumerate(self.incomplete_env_idx):
            if chosen_mch[i] != self.job_last_mch[e, chosen_job[i]]:
                no_load_time[e] = self.transport_time[e, self.agv_current_pos[e, chosen_agv[i]], self.job_last_mch[e, chosen_job[i]] + 1]
                load_time[e] = self.transport_time[e, self.job_last_mch[e, chosen_job[i]] + 1, chosen_mch[i] + 1]
                true_no_load_time[e] = self.true_transport_time[e, self.agv_current_pos[e, chosen_agv[i]], self.job_last_mch[e, chosen_job[i]] + 1]
                true_load_time[e] = self.true_transport_time[e, self.job_last_mch[e, chosen_job[i]] + 1, chosen_mch[i] + 1]
                
        total_transport_time = no_load_time + load_time
        true_total_transport_time = true_no_load_time + true_load_time

        # 时间情况，需要修改
        transport_start_time = np.maximum(self.candidate_free_time[self.incomplete_env_idx, chosen_job], 
                                          self.agv_free_time[self.incomplete_env_idx, chosen_agv] + no_load_time[self.incomplete_env_idx])
        chosen_op_start_time = np.maximum(transport_start_time + load_time[self.incomplete_env_idx], 
                                          self.mch_free_time[self.incomplete_env_idx, chosen_mch])
        self.op_complete_time[self.incomplete_env_idx, chosen_op] = chosen_op_start_time + self.op_process_time[self.incomplete_env_idx, chosen_op, chosen_mch]
        self.candidate_free_time[self.incomplete_env_idx, chosen_job] = self.op_complete_time[self.incomplete_env_idx, chosen_op]
        self.mch_free_time[self.incomplete_env_idx, chosen_mch] = self.op_complete_time[self.incomplete_env_idx, chosen_op]
        self.agv_free_time[self.incomplete_env_idx, chosen_agv] = transport_start_time + load_time[self.incomplete_env_idx]

        true_transport_start_time = np.maximum(self.true_candidate_free_time[self.incomplete_env_idx, chosen_job],
                                          self.true_agv_free_time[self.incomplete_env_idx, chosen_agv] + true_no_load_time[self.incomplete_env_idx])
        true_chosen_op_start_time = np.maximum(true_transport_start_time + true_load_time[self.incomplete_env_idx],
                                       self.true_mch_free_time[self.incomplete_env_idx, chosen_mch])
        self.true_op_complete_time[self.incomplete_env_idx, chosen_op] = true_chosen_op_start_time + self.true_op_process_time[self.incomplete_env_idx, chosen_op, chosen_mch]
        self.true_candidate_free_time[self.incomplete_env_idx, chosen_job] = self.true_op_complete_time[self.incomplete_env_idx, chosen_op]
        self.true_mch_free_time[self.incomplete_env_idx, chosen_mch] = self.true_op_complete_time[self.incomplete_env_idx, chosen_op]
        self.true_agv_free_time[self.incomplete_env_idx, chosen_agv] = true_transport_start_time + true_load_time[self.incomplete_env_idx]

        self.current_makespan[self.incomplete_env_idx] = np.maximum(self.current_makespan[self.incomplete_env_idx], self.true_op_complete_time[self.incomplete_env_idx, chosen_op])

        for e, j in enumerate(self.incomplete_env_idx):
            if candidate_add_flag[e]:
                self.candidate_process_time[j, chosen_job[e]] = self.unmasked_op_process_time[j, chosen_op[e] + 1]
                self.candidate_process_relation[j, chosen_job[e]] = self.reverse_process_relation[j, chosen_op[e] + 1]
            else:
                self.candidate_process_relation[j, chosen_job[e]] = 1

        candidateFT_for_compare = np.expand_dims(self.candidate_free_time, axis=2)
        mchFT_for_compare = np.expand_dims(self.mch_free_time, axis=1)
        self.pair_free_time = np.maximum(candidateFT_for_compare, mchFT_for_compare)

        pair_free_time = self.pair_free_time[self.incomplete_env_idx]
        schedule_matrix = ma.array(pair_free_time, mask=self.candidate_process_relation[self.incomplete_env_idx])

        self.next_schedule_time[self.incomplete_env_idx] = np.min(
            schedule_matrix.reshape(self.number_of_incomplete_envs, -1), axis=1).data

        self.remain_process_relation[self.incomplete_env_idx, chosen_op] = 0
        self.op_scheduled_flag[self.incomplete_env_idx, chosen_op] = 1

        self.deleted_op_nodes = np.logical_and((self.op_complete_time <= self.next_schedule_time[:, np.newaxis]),
                           self.op_scheduled_flag)

        self.delete_mask_fea_j = np.tile(self.deleted_op_nodes[:, :, np.newaxis],
                                         (1, 1, self.op_fea_dim))

        # 更新操作掩码
        object_mask = np.zeros_like(self.op_mask)
        object_mask[:, :, 2] = self.deleted_op_nodes
        object_mask[:, 1:, 0] = self.deleted_op_nodes[:, :-1]
        self.op_mask = np.logical_or(object_mask, self.op_mask).astype(np.float32)
        
        self.mch_queue_last_op_id[self.incomplete_env_idx, chosen_mch] = chosen_op
        self.unscheduled_op_nums[self.incomplete_env_idx] -= 1

        # 更新操作特征
        diff = self.op_complete_time[self.incomplete_env_idx, chosen_op] - self.op_complete_time_low[self.incomplete_env_idx, chosen_op]
        for k, j in enumerate(self.incomplete_env_idx):
            self.op_complete_time_low[j][chosen_op[k]:self.job_last_op_id[j, chosen_job[k]] + 1] += diff[k]
            self.op_match_job_left_op_nums[j][self.job_first_op_id[j, chosen_job[k]]:self.job_last_op_id[j, chosen_job[k]] + 1] -= 1
            self.op_match_job_remain_work[j][self.job_first_op_id[j, chosen_job[k]]:self.job_last_op_id[j, chosen_job[k]] + 1] -= self.op_mean_process_time[j, chosen_op[k]]

        self.op_waiting_time = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.op_waiting_time[self.env_job_idx, self.candidate] = \
            (1 - self.mask) * np.maximum(np.expand_dims(self.next_schedule_time, axis=1)
                                         - self.candidate_free_time, 0) + self.mask * self.op_waiting_time[self.env_job_idx, self.candidate]

        self.op_remain_work = np.maximum(self.op_complete_time - np.expand_dims(self.next_schedule_time, axis=1), 0)
        self.construct_op_features()

        # 更新机器掩码
        self.dynamic_pair_mask = np.copy(self.candidate_process_relation)

        self.unavailable_pairs = np.array([pair_free_time[e] > self.next_schedule_time[j] for e, j in enumerate(self.incomplete_env_idx)])
        self.dynamic_pair_mask[self.incomplete_env_idx] = np.logical_or(self.dynamic_pair_mask[self.incomplete_env_idx],
                                                                        self.unavailable_pairs)

        self.comp_idx = self.logic_operator(~self.dynamic_pair_mask)
        self.mch_mask = self.logic_operator(self.remain_process_relation).sum(axis=-1).astype(bool)
        self.delete_mask_fea_m = np.tile(~(np.sum(self.mch_mask, keepdims=True, axis=-1).astype(bool)),
                                         (1, 1, self.mch_fea_dim))
        self.mch_mask[self.multi_env_mch_diag] = 1

        # 更新机器和对特征
        self.mch_current_available_jc_nums = np.sum(~self.dynamic_pair_mask, axis=1)
        self.mch_current_available_op_nums[self.incomplete_env_idx] -= self.process_relation[self.incomplete_env_idx, chosen_op]

        mch_free_duration = np.expand_dims(self.next_schedule_time[self.
                                           incomplete_env_idx], axis=1) - self.mch_free_time[self.incomplete_env_idx]
        mch_free_flag = mch_free_duration < 0
        self.mch_working_flag[self.incomplete_env_idx] = mch_free_flag + 0
        self.mch_waiting_time[self.incomplete_env_idx] = (1 - mch_free_flag) * mch_free_duration

        self.mch_remain_work[self.incomplete_env_idx] = np.maximum(-mch_free_duration, 0)

        self.construct_mch_features()
        self.construct_pair_features()

        agv_candidate_distance = np.zeros((self.number_of_envs, self.number_of_agvs, self.number_of_jobs))

        # 更新小车特征 修改
        for i, e in enumerate(self.incomplete_env_idx):
            if chosen_mch[i] != self.job_last_mch[e, chosen_job[i]]:
                self.agv_available_flag[e][chosen_agv[i]] = 0
                self.agv_current_pos[e][chosen_agv[i]] = chosen_mch[i] + 1
            for j in range(self.number_of_agvs):
                if self.next_schedule_time[e] > self.agv_free_time[e, j]:
                    self.agv_available_flag[e, j] = 1
                agv_candidate_distance[e, j] = self.transport_time[e, self.agv_current_pos[e, j], self.job_last_mch[e] + 1]

        self.agv_close_candidate = np.min(agv_candidate_distance, axis=-1)
        self.agv_mean_distance = np.mean(agv_candidate_distance, axis=-1)
        self.construct_agv_features()

        # 更新jma特征, 代码待优化
        for e in self.incomplete_env_idx:
            for j in range(self.number_of_jobs):
                for m in range(self.number_of_machines):
                    for a in range(self.number_of_agvs):
                        self.jma_no_load_time[e, j, m, a] = self.transport_time[e, self.agv_current_pos[e, a], self.job_last_mch[e, j] + 1]
                        self.jma_load_time[e, j, m, a] = self.transport_time[e, self.job_last_mch[e, j] + 1, m + 1]
                        if self.candidate_process_time[e, j, m] != 0:
                            self.jma_trans_process_proportion[e, j, m, a] = (self.jma_no_load_time[e, j, m, a] 
                                                                             + self.jma_load_time[e, j, m, a]) / self.candidate_process_time[e, j, m]
        
        self.consrutct_jma_features()

        # for i, e in enumerate(self.incomplete_env_idx):
        #     self.job_last_mch[e, chosen_job[i]] = chosen_mch[i]
        self.job_last_mch[self.incomplete_env_idx, chosen_job] = chosen_mch

        # 奖励函数（原始）
        reward = self.max_endTime - np.max(self.op_complete_time_low, axis=1)
        
        self.max_endTime = np.max(self.op_complete_time_low, axis=1)

        self.state.update(self.fea_j, self.op_mask, self.fea_m, self.mch_mask,
                          self.dynamic_pair_mask, self.comp_idx, self.candidate,
                          self.fea_pairs, self.fea_a, self.fea_jma)
        self.done_flag = self.step_count >= self.env_number_of_ops

        return self.state, np.array(reward), self.done_flag


    # 以下为内部函数
    def initial_vars(self):
        '''
            1、状态变量初始化, 仅指定变量的维度, 不具体赋值
            2、每次重置环境时, 调用该函数来重置变量的值
            3、定义的变量均为动态特征
            4、np.copy()函数是浅拷贝，修改新变量会影响旧变量
        '''
        self.step_count = 0  # 调度次数
        self.done_flag = np.full(shape=(self.number_of_envs,), fill_value=0, dtype=bool)  # [E]
        self.current_makespan = np.full(self.number_of_envs, float("-inf"))  # [E]
        self.mch_queue = np.full(shape=[self.number_of_envs, self.number_of_machines,
                                        self.max_number_of_ops + 1], fill_value=-99, dtype=int)  # [E, M, N_m+1]
        self.mch_queue_len = np.zeros((self.number_of_envs, self.number_of_machines), dtype=int)  # [E, M]
        self.mch_queue_last_op_id = np.zeros((self.number_of_envs, self.number_of_machines), dtype=int)
        self.op_complete_time = np.zeros((self.number_of_envs, self.max_number_of_ops))  # [E, M, N_m]

        self.next_schedule_time = np.zeros(self.number_of_envs)  # 每次规划的时刻，重要！！！
        self.candidate_free_time = np.zeros((self.number_of_envs, self.number_of_jobs))

        # 未归一化的原始变量
        self.true_op_complete_time = np.zeros((self.number_of_envs, self.max_number_of_ops))
        self.true_candidate_free_time = np.zeros((self.number_of_envs, self.number_of_jobs))
        self.true_mch_free_time = np.zeros((self.number_of_envs, self.number_of_machines))
        self.true_agv_free_time = np.zeros((self.number_of_envs, self.number_of_agvs))

        self.candidate = np.copy(self.job_first_op_id)  # 初始的候选操作为每个job的第一个操作 shape: [E, J]

        self.mask = np.full(shape=(self.number_of_envs, self.number_of_jobs), fill_value=0, dtype=bool)

        self.unscheduled_op_nums = np.copy(self.env_number_of_ops) 
        # 操作特征
        self.op_available_mch_nums = np.copy(self.compatible_op) / self.number_of_machines  # fea_j: 4
        self.op_scheduled_flag = np.zeros((self.number_of_envs, self.max_number_of_ops))  # fea_j: 5 
        self.op_remain_work = np.zeros((self.number_of_envs, self.max_number_of_ops)) # fea_j: 10
        self.op_waiting_time = np.zeros((self.number_of_envs, self.max_number_of_ops))  # fea_j: 9

        # 机器特征
        self.mch_free_time = np.zeros((self.number_of_envs, self.number_of_machines))  # fea_m: 5
        self.mch_waiting_time = np.zeros((self.number_of_envs, self.number_of_machines))  # fea_m: 6
        self.mch_working_flag = np.zeros((self.number_of_envs, self.number_of_machines))  # fea_m: 7
        self.mch_remain_work = np.zeros((self.number_of_envs, self.number_of_machines))  # fea_m: 8

        # agv特征
        self.agv_available_flag = np.ones((self.number_of_envs, self.number_of_agvs)).astype(bool)  # fea_a: 1
        self.agv_free_time = np.zeros((self.number_of_envs, self.number_of_agvs))  # fea_a: 2
        self.agv_current_pos = np.zeros((self.number_of_envs, self.number_of_agvs)).astype(int)  # fea_a: 3
        self.agv_mean_distance = np.zeros((self.number_of_envs, self.number_of_agvs))  # fea_a: 4, 记录小车到候选者的平均距离
        self.agv_close_candidate = np.zeros((self.number_of_envs, self.number_of_agvs)).astype(int)  # fea_a: 5

        # 动作对的特征
        self.jma_no_load_time = np.zeros((self.number_of_envs, self.number_of_jobs, self.number_of_machines, self.number_of_agvs))
        self.jma_load_time = np.zeros((self.number_of_envs, self.number_of_jobs, self.number_of_machines, self.number_of_agvs))
        self.jma_trans_process_proportion = np.zeros((self.number_of_envs, self.number_of_jobs, self.number_of_machines, self.number_of_agvs))

        self.pair_free_time = np.zeros((self.number_of_envs, self.number_of_jobs, self.number_of_machines))
        self.remain_process_relation = np.copy(self.process_relation)
        self.delete_mask_fea_j = np.full(shape=(self.number_of_envs, self.max_number_of_ops, self.op_fea_dim), fill_value=0, dtype=bool)

        # 记录每一个job的上一个操作的机器 [E, J]
        self.job_last_mch = -1 * np.ones((self.number_of_envs, self.number_of_jobs)).astype(np.int)

    def construct_op_features(self):

        self.fea_j = np.stack((self.op_scheduled_flag,
                               self.op_complete_time_low,
                               self.op_min_process_time,
                               self.process_time_span,
                               self.op_mean_process_time,
                               self.op_waiting_time,
                               self.op_remain_work,
                               self.op_match_job_left_op_nums,
                               self.op_match_job_remain_work,
                               self.op_available_mch_nums), axis=2)

        if self.flag_exist_dummy_node:
            mask = np.logical_or(self.dummy_mask_fea_j, self.delete_mask_fea_j)
        else:
            mask = self.delete_mask_fea_j

        self.fea_j[mask] = 0
        num_delete_nodes = np.count_nonzero(mask[:, :, 0], axis=1)
        num_delete_nodes = num_delete_nodes[:, np.newaxis]
        num_left_nodes = self.max_number_of_ops - num_delete_nodes
        num_left_nodes = np.maximum(num_left_nodes, 1e-8)

        mean_fea_j = np.sum(self.fea_j, axis=1) / num_left_nodes
        temp = np.where(self.delete_mask_fea_j, mean_fea_j[:, np.newaxis, :], self.fea_j)
        
        var_fea_j = np.var(temp, axis=1)
        std_fea_j = np.sqrt(var_fea_j * self.max_number_of_ops / num_left_nodes)

        self.fea_j = ((temp - mean_fea_j[:, np.newaxis, :]) / (std_fea_j[:, np.newaxis, :] + 1e-8))      

    def construct_mch_features(self):
        self.fea_m = np.stack((self.mch_current_available_jc_nums,
                               self.mch_current_available_op_nums,
                               self.mch_min_process_time,
                               self.mch_mean_process_time,
                               self.mch_waiting_time,
                               self.mch_remain_work,
                               self.mch_free_time,
                               self.mch_working_flag), axis=2)
        
        self.fea_m[self.delete_mask_fea_m] = 0
        num_delete_mchs = np.count_nonzero(self.delete_mask_fea_m[:, :, 0], axis=1)
        num_delete_mchs = num_delete_mchs[:, np.newaxis]
        num_left_mchs = self.number_of_machines - num_delete_mchs
        num_left_mchs = np.maximum(num_left_mchs, 1e-8)

        mean_fea_m = np.sum(self.fea_m, axis=1) / num_left_mchs

        temp = np.where(self.delete_mask_fea_m,
                        mean_fea_m[:, np.newaxis, :], self.fea_m)
        var_fea_m = np.var(temp, axis=1)
        std_fea_m = np.sqrt(var_fea_m * self.number_of_machines / num_left_mchs)

        self.fea_m = ((temp - mean_fea_m[:, np.newaxis, :]) / \
                      (std_fea_m[:, np.newaxis, :] + 1e-8))

    def construct_agv_features(self):
        self.fea_a = np.stack((self.agv_available_flag,
                               self.agv_current_pos,
                               self.agv_free_time,
                               self.agv_mean_distance,
                               self.agv_close_candidate,
                               self.trans_process_proportion), axis=2)  # shape: [E, num_a, 6]
        mean_fea_a = np.mean(self.fea_a, axis=1)
        std_fea_a = np.std(self.fea_a, axis=1)
        self.fea_a = ((self.fea_a - mean_fea_a[:, np.newaxis, :]) / (std_fea_a[:, np.newaxis, :] + 1e-8))

    def construct_pair_features(self):
        remain_op_pt = ma.array(self.op_process_time, mask=~self.remain_process_relation)

        chosen_op_max_pt = np.expand_dims(self.op_max_process_time[self.env_job_idx, self.candidate], axis=-1)

        max_remain_op_pt = np.max(np.max(remain_op_pt, axis=1, keepdims=True), axis=2, keepdims=True) \
            .filled(0 + 1e-8)

        mch_max_remain_op_pt = np.max(remain_op_pt, axis=1, keepdims=True). \
            filled(0 + 1e-8)

        pair_max_pt = np.max(np.max(self.candidate_process_time, axis=1, keepdims=True),
                             axis=2, keepdims=True) + 1e-8

        mch_max_candidate_pt = np.max(self.candidate_process_time, axis=1, keepdims=True) + 1e-8

        pair_wait_time = self.op_waiting_time[self.env_job_idx, self.candidate][:, :,
                         np.newaxis] + self.mch_waiting_time[:, np.newaxis, :]

        chosen_job_remain_work = np.expand_dims(self.op_match_job_remain_work
                                                [self.env_job_idx, self.candidate],
                                                axis=-1) + 1e-8

        # self.candidate_process_time: [E, J, M]
        self.fea_pairs = np.stack((self.candidate_process_time,
                                   self.candidate_process_time / chosen_op_max_pt,
                                   self.candidate_process_time / mch_max_candidate_pt,
                                   self.candidate_process_time / max_remain_op_pt,
                                   self.candidate_process_time / mch_max_remain_op_pt,
                                   self.candidate_process_time / pair_max_pt,
                                   self.candidate_process_time / chosen_job_remain_work,
                                   pair_wait_time), axis=-1)

    def consrutct_jma_features(self):
        self.fea_jma = np.stack((self.jma_no_load_time,
                                 self.jma_load_time,
                                 self.jma_trans_process_proportion), axis=-1)
    
    def logic_operator(self, x, flagT=True):
        if flagT:
            x = x.transpose(0, 2, 1)
        d1 = np.expand_dims(x, 2)
        d2 = np.expand_dims(x, 1)

        return np.logical_and(d1, d2).astype(np.float32)
    