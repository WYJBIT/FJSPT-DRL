import numpy as np
import matplotlib.pyplot as plt

def iga_result():
    pth = './test_results/IGA-2/'
    file_name = ['10x5x2/result.txt', '10x5x5/result.txt', '20x5x5/result.txt', '20x10x10/result.txt']

    for i in range(4):
        file = open(pth+file_name[i], encoding='utf-8')
        data = file.readlines()
        mk, t = [], []
        for n in range(len(data)):
            ls = data[n].split(' ')
            mk.append(float(ls[0]))
            t.append(float(ls[1]))
        print(file_name)
        print(f'makespan: {sum(mk) / len(mk)}')
        print(f'time: {sum(t) / len(t)}')

def or_result():
    pth = './or_solution/agv-v2/'
    file_name = ['10x5.txt']

    file = open(pth+file_name[0], encoding='utf-8')
    data = file.readlines()
    mk, t = [], []
    for n in range(len(data)):
        ls = data[n].split(' ')
        mk.append(float(ls[0]))
        t.append(float(ls[1]))
    print(file_name)
    print(f'makespan: {sum(mk) / len(mk)}')
    print(f'time: {sum(t) / len(t)}')

def gap():
    mk = [[381.38, 370.33, 324.75, 346.97, 137.68, 191.62, 220.15],
          [169.48, 160.76, 170.67, 155.68, 88.74, 96.71, 112.09],
          [337.50, 336.98, 338.74, 324.53, 218, 171.96, 186.67],
          [400.02, 378.85, 395.85, 364.29, 283.90, 179.97, 187.43]]
    mk = np.array(mk)
    for i in range(4):
        print((mk[i]-np.min(mk[i])) / np.min(mk[i]) * 100)


def plot_mk():
    file_val = open("./train_log/agv/valiquality_10x5x5.txt")
    file_tr = open("./train_log/agv/train_10x5x5.txt")
    file_re = open("./train_log/agv/reward_10x5x5.txt")
    

    val = eval(file_val.readline())
    train = np.array(eval(file_tr.readline()))
    reward = eval(file_re.readline())

    # plt.subplot(121)
    plt.plot(train, label='训练')
    plt.plot(range(10, (len(val) + 1) * 10, 10), val, color='#FD763F', label='验证' )
    plt.xlabel('训练轮数')
    plt.ylabel('完工时间')
    plt.legend(loc='upper right')
    plt.grid(alpha=0.5)
    # plt.subplot(122)
    # plt.plot(reward, color='#E84446', label='reward')
    # plt.xlabel('episodes')
    # plt.ylabel('reward')
    # plt.legend(loc='upper right')
    # plt.grid(alpha=0.5)
    plt.show()

def plot_box():
    iga_1_file = open("./test_results/IGA/10x5x5/result.txt")
    iga_2_file = open("./test_results/IGA-2/10x5x5/result.txt")
    iga_3_file = open("./test_results/IGA/20x10x10/result.txt")
    iga_4_file = open("./test_results/IGA-2/20x10x10/result.txt")
    rl_1_file = open("./test_results/agv/model_10x5x5/Result_10x5x5_full.txt")
    rl_2_file = open("./test_results/agv-v2/model_10x5x5/Result_10x5x5_full.txt")
    rl_3_file = open("./test_results/agv/model_20x10x10/Result_20x10x10_full.txt")
    rl_4_file = open("./test_results/agv-v2/model_20x10x10/Result_20x10x10_full.txt")

    rl_1 = rl_1_file.readlines()
    for n in range(len(rl_1)):
        rl_1[n] = float(rl_1[n])
    rl_2 = rl_2_file.readlines()
    for n in range(len(rl_2)):
        rl_2[n] = float(rl_2[n])
    rl_3 = rl_3_file.readlines()
    for n in range(len(rl_3)):
        rl_3[n] = float(rl_3[n])
    rl_4 = rl_4_file.readlines()
    for n in range(len(rl_4)):
        rl_4[n] = float(rl_4[n])
    
    
    iga_1_data = iga_1_file.readlines()
    iga_1 = []
    for n in range(len(iga_1_data)):
        ls = iga_1_data[n].split(' ')
        iga_1.append(float(ls[0]))
    iga_2_data = iga_2_file.readlines()
    iga_2 = []
    for n in range(len(iga_2_data)):
        ls = iga_2_data[n].split(' ')
        iga_2.append(float(ls[0]))
    iga_3_data = iga_3_file.readlines()
    iga_3 = []
    for n in range(len(iga_3_data)):
        ls = iga_3_data[n].split(' ')
        iga_3.append(float(ls[0]))
    iga_4_data = iga_4_file.readlines()
    iga_4 = []
    for n in range(len(iga_4_data)):
        ls = iga_4_data[n].split(' ')
        iga_4.append(float(ls[0]))
    
    pdr_1 = np.load("./test_results/agv/heuristic/10x5x5/Result_MWKR_10x5x5.npy")[:, 0]
    pdr_2 = np.load("./test_results/agv-v2/heuristic/10x5x5/Result_MWKR_10x5x5.npy")[:, 0]
    pdr_3 = np.load("./test_results/agv/heuristic/20x10x10/Result_MWKR_20x10x10.npy")[:, 0]
    pdr_4 = np.load("./test_results/agv-v2/heuristic/20x10x10/Result_MWKR_20x10x10.npy")[:, 0]

    rl_1 = np.array(rl_1).reshape(100, 1)
    pdr_1 = pdr_1.reshape(100, 1)
    iga_1 = np.array(iga_1).reshape(100, 1)

    rl_2 = np.array(rl_2).reshape(100, 1)
    pdr_2 = pdr_2.reshape(100, 1)
    iga_2 = np.array(iga_2).reshape(100, 1)

    rl_3 = np.array(rl_3).reshape(100, 1)
    pdr_3 = pdr_3.reshape(100, 1)
    iga_3 = np.array(iga_3).reshape(100, 1)

    rl_4 = np.array(rl_4).reshape(100, 1)
    pdr_4 = pdr_4.reshape(100, 1)
    iga_4 = np.array(iga_4).reshape(100, 1)
    
    data_1 = np.concatenate((rl_1, pdr_1, iga_1), axis=1)
    data_2 = np.concatenate((rl_2, pdr_2, iga_2), axis=1)
    data_3 = np.concatenate((rl_3, pdr_3, iga_3), axis=1)
    data_4 = np.concatenate((rl_4, pdr_4, iga_4), axis=1)
    print(data_2.shape)
    
    plt.subplot(221)
    plt.title("D1-10x5x5")
    plt.boxplot(data_1, showmeans=True, showfliers=False)
    plt.xticks(ticks=[1,2,3],labels=["RL-G","MWKR", "IGA"])
    
    plt.subplot(222)
    plt.title("D2-10x5x5")
    plt.boxplot(data_2, showmeans=True, showfliers=False)
    plt.xticks(ticks=[1,2,3],labels=["RL-G","MWKR", "IGA"])

    plt.subplot(223)  
    plt.title("D1-20x10x10")
    plt.boxplot(data_3, showmeans=True, showfliers=False)
    plt.xticks(ticks=[1,2,3],labels=["RL-G","MWKR", "IGA"])

    plt.subplot(224)  
    plt.title("D2-20x10x10")
    plt.boxplot(data_4, showmeans=True, showfliers=False)
    plt.xticks(ticks=[1,2,3],labels=["RL-G","MWKR", "IGA"])
    plt.show()
    
# plot_mk()
plot_box()