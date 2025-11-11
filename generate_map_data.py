from data_utils import generate_map
import os
import sys
from tqdm import tqdm
import numpy as np

def main(case_num, n_m, min_trans_time, max_trans_time, flag='test'):
    if flag == 'test':
        dir = f'./data/test/map/{n_m}/'
    else:
        dir = f'./data/valid/map/{n_m}/'
    if not os.path.exists(dir):
        os.makedirs(dir)
    map_data = generate_map(n_env=case_num,n_m=n_m, t_min=min_trans_time, t_max=max_trans_time + 1)
    for i in range(case_num):
        filename = '{}.txt'.format(i + 1)
        path = dir + filename
        file = open(path, 'w')
        for row in range(n_m + 1):
            for col in range(n_m + 1):
                file.write(str(map_data[i][row][col]))
                if col != n_m:
                    file.write(' ')
            if row != n_m:
                file.write('\n')
    file.close()
    print('success!!')

for i in (20, 25):
    main(case_num=100, n_m=i, min_trans_time=1, max_trans_time=20, flag='test')
