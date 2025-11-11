from common_utils import nonzero_averaging
from model.attention_layer import *
from model.sub_layers import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from params import configs

class TripleAttentionNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.fea_a_input_dim = config.fea_a_input_dim

        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.num_heads_AAB = config.num_heads_AAB
        self.last_layer_activate = nn.ELU()
        self.num_dan_layers = len(self.num_heads_OAB)

        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB
        num_heads_AAB_per_layer = [1] + self.num_heads_AAB

        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim
        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim
        a_input_dim_per_layer = [self.fea_a_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()
        self.agv_attention_blocks = torch.nn.ModuleList()

        for i in range(self.num_dan_layers):
            self.op_attention_blocks.append(
                MultiHeadOpAttnBlock(
                    input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_OAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

        for i in range(self.num_dan_layers):
            self.mch_attention_blocks.append(
                MultiHeadMchAttnBlock(
                    node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                    edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )
        
        for i in range(self.num_dan_layers):
            self.agv_attention_blocks.append(
                MultiHeadAgvAttnBlock(
                    node_input_dim=num_heads_AAB_per_layer[i] * a_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, fea_a):
        sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(sz_b, -1, J)

        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1). \
                repeat(1, 1, fea_j.shape[-1]).type(torch.int64)

            # fea_j_jc: candidate features with shape [sz_b, N, J]
            fea_j_jc = torch.gather(fea_j, 1, candidate_idx).type(torch.float32)
            comp_val_layer = torch.matmul(comp_idx_for_mul,
                                     fea_j_jc).reshape(sz_b, M, M, -1)
            fea_j = self.op_attention_blocks[layer](fea_j, op_mask)
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)
            fea_a = self.agv_attention_blocks[layer](fea_a)

        fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)
        fea_a_global = nonzero_averaging(fea_a)

        return fea_j, fea_m, fea_a, fea_j_global, fea_m_global, fea_a_global


class DualAttentionNetwork(nn.Module):
    def __init__(self, config):
        """
            The implementation of dual attention network (DAN)
        :param config: a package of parameters
        """
        super(DualAttentionNetwork, self).__init__()

        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.last_layer_activate = nn.ELU()

        self.num_dan_layers = len(self.num_heads_OAB)
        assert len(config.num_heads_MAB) == self.num_dan_layers
        assert len(self.output_dim_per_layer) == self.num_dan_layers
        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB

        # mid_dim = [self.embedding_output_dim] * (self.num_dan_layers - 1)
        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim

        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()

        for i in range(self.num_dan_layers):
            self.op_attention_blocks.append(
                MultiHeadOpAttnBlock(
                    input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_OAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

        for i in range(self.num_dan_layers):
            self.mch_attention_blocks.append(
                MultiHeadMchAttnBlock(
                    node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                    edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx):
        """
        :param candidate: the index of candidates  [sz_b, J]
        :param fea_j: input operation feature vectors with shape [sz_b, N, 8]
        :param op_mask: used for masking nonexistent predecessors/successor
                        (with shape [sz_b, N, 3])
        :param fea_m: input machine feature vectors with shape [sz_b, M, 6]
        :param mch_mask: used for masking attention coefficients (with shape [sz_b, M, M])
        :param comp_idx: a tensor with shape [sz_b, M, M, J] used for computing T_E
                    the value of comp_idx[i, k, q, j] (any i) means whether
                    machine $M_k$ and $M_q$ are competing for candidate[i,j]
        :return:
            fea_j.shape = [sz_b, N, output_dim]
            fea_m.shape = [sz_b, M, output_dim]
            fea_j_global.shape = [sz_b, output_dim]
            fea_m_global.shape = [sz_b, output_dim]
        """
        sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(sz_b, -1, J)

        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1). \
                repeat(1, 1, fea_j.shape[-1]).type(torch.int64)

            # fea_j_jc: candidate features with shape [sz_b, N, J]
            fea_j_jc = torch.gather(fea_j, 1, candidate_idx).type(torch.float32)
            comp_val_layer = torch.matmul(comp_idx_for_mul,
                                     fea_j_jc).reshape(sz_b, M, M, -1)
            fea_j = self.op_attention_blocks[layer](fea_j, op_mask)
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)

        fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)

        return fea_j, fea_m, fea_j_global, fea_m_global
    
class DualAttentionNetworkwithAgv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.fea_a_input_dim = config.fea_a_input_dim

        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.num_heads_AAB = config.num_heads_AAB
        self.last_layer_activate = nn.ELU()
        self.num_dan_layers = len(self.num_heads_OAB)

        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB

        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim
        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()

        # for i in range(self.num_dan_layers):
        #     self.op_attention_blocks.append(
        #         MultiHeadOpAttnBlock(
        #             input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
        #             num_heads=self.num_heads_OAB[i],
        #             output_dim=self.output_dim_per_layer[i],
        #             concat=True if i < self.num_dan_layers - 1 else False,
        #             activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
        #             dropout_prob=self.dropout_prob
        #         )
        #     )

        for i in range(self.num_dan_layers):
            self.mch_attention_blocks.append(
                MultiHeadMchAttnBlock(
                    node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                    edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

        self.MLP_op = nn.ModuleList()
        self.MLP_op.append(nn.Sequential(
            nn.Linear(13, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        ))
        self.MLP_op.append(nn.Sequential(
            nn.Linear(131, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 8)
        ))

        

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, fea_a):
        sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(sz_b, -1, J)

        # print(f'fea_j_input.shape: {fea_j.shape}')
        # print(f'op_mask_input.shape: {op_mask.shape}')
        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1). \
                repeat(1, 1, fea_j.shape[-1]).type(torch.int64)

            # fea_j_jc: candidate features with shape [sz_b, N, J]
            # print(f'fea_j_shape_{layer}_input: {fea_j.shape}')
            fea_j_jc = torch.gather(fea_j, 1, candidate_idx).type(torch.float32)
            # print(f'fea_j_jc_shape_{layer}: {fea_j_jc.shape}')
            comp_val_layer = torch.matmul(comp_idx_for_mul,
                                     fea_j_jc).reshape(sz_b, M, M, -1)
            # print(f'comp_val_layer_shape_{layer}: {comp_val_layer.shape}')
            # fea_j = self.op_attention_blocks[layer](fea_j, op_mask)

            fea_j =self.MLP_op[layer](torch.cat((fea_j, op_mask), -1))
            # print(f'fea_j_shape_{layer}_output: {fea_j.shape}')
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)

        # print(f'fea_j_output.shape: {fea_j.shape}')
        # print('\n')
        fea_j_global = nonzero_averaging(fea_j)
        # fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)
        fea_a_global = nonzero_averaging(fea_a)

        return fea_j, fea_m, fea_a, fea_j_global, fea_m_global, fea_a_global


class DANIEL(nn.Module):
    def __init__(self, config):
        """
            The implementation of the proposed learning framework for fjsp
        :param config: a package of parameters
        """
        super(DANIEL, self).__init__()
        device = torch.device(config.device)

        # pair features input dim with fixed value
        self.pair_input_dim = 8
        self.fea_a_dim = 6
        self.fea_jma_dim = 3

        self.embedding_output_dim = config.layer_fea_output_dim[-1]

        # version 1 !!!!
        # self.feature_exact = DualAttentionNetwork(config).to(device)

        # version 2 !!!!
        # self.feature_exact = TripleAttentionNetwork(config).to(device)

        # version 3 !!!!
        # self.feature_exact = DualAttentionNetworkwithAgv(config).to(device)

        if config.use_attn_network:
            self.feature_exact = TripleAttentionNetwork(config).to(device)
            self.fea_a_dim_out = 8
        else:
            self.feature_exact = DualAttentionNetworkwithAgv(config).to(device)
            self.fea_a_dim_out = 6

        self.actor = Actor(config.num_mlp_layers_actor, 4 * self.embedding_output_dim + self.pair_input_dim + self.fea_jma_dim + self.fea_a_dim_out,
                           config.hidden_dim_actor, 1).to(device)
        # the input of actor_agv: [agv_feature, chosen_job, chosen_mch]
        self.critic = Critic(config.num_mlp_layers_critic, 2 * self.embedding_output_dim + self.fea_jma_dim + self.fea_a_dim_out, config.hidden_dim_critic,
                             1).to(device)

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, dynamic_pair_mask, fea_pairs, fea_a, fea_jma):
        """
        :param candidate: the index of candidate operations with shape [sz_b, J]
        :param fea_j: input operation feature vectors with shape [sz_b, N, 10]
        :param op_mask: used for masking nonexistent predecessors/successor
                        (with shape [sz_b, N, 3])
        :param fea_m: input operation feature vectors with shape [sz_b, M, 8]
        :param mch_mask: used for masking attention coefficients (with shape [sz_b, M, M])
        :param comp_idx: a tensor with shape [sz_b, M, M, J] used for computing T_E
                    the value of comp_idx[i, k, q, j] (any i) means whether
                    machine $M_k$ and $M_q$ are competing for candidate[i,j]
        :param dynamic_pair_mask: a tensor with shape [sz_b, J, M], used for masking
                            incompatible op-mch pairs
        :param fea_pairs: pair features with shape [sz_b, J, M, 8]
        :param fea_a: input agv feature vectors with shape [sz_b, A, 6]
        :param fea_jma: [sz_b, J, M, A, 3]
        :return:
            pi: scheduling policy with shape [sz_b, J*M]
            pi_agv: scheduling policy of agvs with shape [sz_b, A]
            v: the value of state with shape [sz_b, 1]
        """

        A = fea_a.shape[1]
        fea_j, fea_m, fea_a, fea_j_global, fea_m_global, fea_a_global = self.feature_exact(fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, fea_a)
        # fea_j, fea_m, fea_j_global, fea_m_global = self.feature_exact(fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx) # version 2

        
        sz_b, M, _, J = comp_idx.size()
        d = fea_j.size(-1)

        # collect the input of decision-making network
        candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, d)
        candidate_idx = candidate_idx.type(torch.int64)

        Fea_j_JC = torch.gather(fea_j, 1, candidate_idx)

        Fea_j_JC_serialized = Fea_j_JC.unsqueeze(2).unsqueeze(3).repeat(1, 1, M, A, 1).reshape(sz_b, M * J * A, d)
        Fea_m_serialized = fea_m.unsqueeze(1).unsqueeze(3).repeat(1, J, 1, A, 1).reshape(sz_b, M * J * A, d)

        Fea_a_serialized = fea_a.unsqueeze(1).unsqueeze(2).repeat(1, J, M, 1, 1).reshape(sz_b, M * J * A, self.fea_a_dim_out)

        Fea_Gj_input = fea_j_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)
        Fea_Gm_input = fea_m_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)

        fea_pairs = fea_pairs.unsqueeze(3).repeat(1, 1, 1, A, 1).reshape(sz_b, M * J * A, self.pair_input_dim)

        fea_jma = fea_jma.reshape(sz_b, M * J * A, self.fea_jma_dim)
        
        # candidate_feature.shape = [sz_b, J*M, 4*output_dim + 8 + 12]
        candidate_feature = torch.cat((Fea_j_JC_serialized, Fea_m_serialized, Fea_Gj_input,
                                       Fea_Gm_input, fea_pairs, Fea_a_serialized, fea_jma), dim=-1)
        
        # 将所有的特征输入网络，输出候选分数 candidate_scores.shape = [sz_b, J*M] 相当于对每一种组合进行评估
        candidate_scores = self.actor(candidate_feature)  
        candidate_scores = candidate_scores.squeeze(-1)

        # masking incompatible op-mch pairs
        dynamic_pair_mask = dynamic_pair_mask.unsqueeze(3).repeat(1, 1, 1, A)
        candidate_scores[dynamic_pair_mask.reshape(sz_b, -1).type(torch.bool)] = float('-inf')
        # pi.shape = [sz_b, J*M*A]
        pi = F.softmax(candidate_scores, dim=1)

        fea_jma_global = nonzero_averaging(fea_jma)
        global_feature = torch.cat((fea_j_global, fea_m_global, fea_a_global, fea_jma_global), dim=-1)  # [sz_b, 19]
        v = self.critic(global_feature)  # critic对整个图的状态嵌入计算价值

        return pi, v