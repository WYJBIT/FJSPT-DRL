from ortools.sat.python import cp_model
import numpy as np
import time
import os
from tqdm import tqdm
import sys
from params import configs
from data_utils import pack_data_from_config, load_map_data
import collections

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


def solve_instances(config):
    """
        Solve 'test_data' from 'data_source' using OR-Tools
        with time limits 'max_solve_time' for each instance,
        and save the result to './or_solution/{data_source}'
    :param config: a package of parameters
    :return:
    """
    # p = psutil.Process()
    # p.cpu_affinity(range(config.low, config.high))

    if not os.path.exists(f'./or_solution/{config.data_source}'):
        os.makedirs(f'./or_solution/{config.data_source}')

    data_list = pack_data_from_config(config.data_source, config.test_data)

    save_direc = f'./or_solution/{config.data_source}'
    if not os.path.exists(save_direc):
        os.makedirs(save_direc)
    
    test_map = []
    for i in range(100):
        map = load_map_data(n_m=10, idx=i+1)
        test_map.append(map)
    test_map = np.array(test_map).astype(np.int64)
    

    for data in data_list:
        dataset = data[0]
        data_name = data[1]
        file_name = save_direc + f'/{data_name}.txt'
        result_file = open(file_name, 'a')

        if config.cover_flag:
            print("-" * 25 + "Solve Setting" + "-" * 25)
            print(f"solve data name : {data_name}")
            print(f"path : ./data/{config.data_source}/{data_name}")

            # search for the start index
            # 20x5 从13开始
            for k in tqdm(range(0, 1), file=sys.stdout, desc="progress", colour='blue'):
                print(f'\nstart_time: {time.ctime()}')
                jobs, num_machines = matrix_to_the_format_for_solving(dataset[0][k], dataset[1][k])
                solution, solveTime = fjsp_transport_solver(jobs=jobs, num_machines=num_machines, time_limits=config.max_solve_time,
                                                            map=test_map[k])
                tqdm.write(
                    f"Instance {k + 1}, solution:{solution}, solveTime:{solveTime}, systemtime:{time.strftime('%m-%d %H:%M:%S')}")
                result_file.write(f'{solution} {solveTime}\n')
            result_file.close()
            print("Finish!!!")


def matrix_to_the_format_for_solving(job_length, op_pt):
    """
        Convert matrix form of the data into the format needed by OR-Tools
    :param job_length: the number of operations in each job (shape [J])
    :param op_pt: the processing time matrix with shape [N, M],
                where op_pt[i,j] is the processing time of the ith operation
                on the jth machine or 0 if $O_i$ can not process on $M_j$
    :return:
    """
    num_ops, num_machines = op_pt.shape
    num_jobs = job_length.shape[0]
    jobs = []
    op_idx = 0
    for j in range(num_jobs):
        job_msg = []
        for k in range(job_length[j]):
            able_mchs = np.where(op_pt[op_idx] != 0)[0]
            op_msg = [(op_pt[op_idx, k], k) for k in able_mchs]
            job_msg.append(op_msg)
            op_idx += 1
        jobs.append(job_msg)
    return jobs, num_machines


def fjsp_solver(jobs, num_machines, time_limits):
    """
        solve a fjsp instance by OR-Tools
        (imported from https://github.com/google/or-tools/blob/master/examples/python/flexible_job_shop_sat.py)
    :param jobs: a list of processing information
        eg. jobs = [  # task = (processing_time, machine_id)
                        [  # Job 0
                            [(3, 0), (1, 1), (5, 2)],  # task 0 with 3 alternatives
                            [(2, 0), (4, 1), (6, 2)],  # task 1 with 3 alternatives
                            [(2, 0), (3, 1), (1, 2)],  # task 2 with 3 alternatives
                        ],
                        [  # Job 1
                            [(2, 0), (3, 1), (4, 2)],
                            [(1, 0), (5, 1), (4, 2)],
                            [(2, 0), (1, 1), (4, 2)],
                        ],
                        [  # Job 2
                            [(2, 0), (1, 1), (4, 2)],
                            [(2, 0), (3, 1), (4, 2)],
                            [(3, 0), (1, 1), (5, 2)],
                        ],
                    ]
    :param num_machines: the number of machines
    :param time_limits: the time limits for solving the instance
    :return:
    """

    num_jobs = len(jobs)
    all_jobs = range(num_jobs)

    all_machines = range(num_machines)

    # Model the flexible jobshop problem.
    model = cp_model.CpModel()

    horizon = 0
    for job in jobs:
        for task in job:
            max_task_duration = 0
            for alternative in task:
                max_task_duration = max(max_task_duration, alternative[0])
            horizon += max_task_duration

    # print('Horizon = %i' % horizon)

    # Global storage of variables.
    intervals_per_resources = collections.defaultdict(list)
    starts = {}  # indexed by (job_id, task_id).
    presences = {}  # indexed by (job_id, task_id, alt_id).
    job_ends = []

    # Scan the jobs and create the relevant variables and intervals.
    for job_id in all_jobs:
        job = jobs[job_id]
        num_tasks = len(job)
        previous_end = None
        for task_id in range(num_tasks):
            task = job[task_id]

            min_duration = task[0][0]
            max_duration = task[0][0]

            num_alternatives = len(task)
            all_alternatives = range(num_alternatives)

            for alt_id in range(1, num_alternatives):
                alt_duration = task[alt_id][0]
                min_duration = min(min_duration, alt_duration)
                max_duration = max(max_duration, alt_duration)

            # Create main interval for the task.
            suffix_name = '_j%i_t%i' % (job_id, task_id)
            start = model.NewIntVar(0, horizon, 'start' + suffix_name)
            duration = model.NewIntVar(min_duration, max_duration,
                                       'duration' + suffix_name)
            end = model.NewIntVar(0, horizon, 'end' + suffix_name)
            interval = model.NewIntervalVar(start, duration, end,
                                            'interval' + suffix_name)

            # Store the start for the solution.
            starts[(job_id, task_id)] = start

            # Add precedence with previous task in the same job.
            if previous_end is not None:
                model.Add(start >= previous_end)
            previous_end = end

            # Create alternative intervals.
            if num_alternatives > 1:
                l_presences = []
                for alt_id in all_alternatives:
                    alt_suffix = '_j%i_t%i_a%i' % (job_id, task_id, alt_id)
                    l_presence = model.NewBoolVar('presence' + alt_suffix)
                    l_start = model.NewIntVar(0, horizon, 'start' + alt_suffix)
                    l_duration = task[alt_id][0]
                    l_end = model.NewIntVar(0, horizon, 'end' + alt_suffix)
                    l_interval = model.NewOptionalIntervalVar(
                        l_start, l_duration, l_end, l_presence,
                        'interval' + alt_suffix)
                    l_presences.append(l_presence)

                    # Link the master variables with the local ones.
                    model.Add(start == l_start).OnlyEnforceIf(l_presence)
                    model.Add(duration == l_duration).OnlyEnforceIf(l_presence)
                    model.Add(end == l_end).OnlyEnforceIf(l_presence)

                    # Add the local interval to the right machine.
                    intervals_per_resources[task[alt_id][1]].append(l_interval)

                    # Store the presences for the solution.
                    presences[(job_id, task_id, alt_id)] = l_presence

                # Select exactly one presence variable.
                model.AddExactlyOne(l_presences)
            else:
                intervals_per_resources[task[0][1]].append(interval)
                presences[(job_id, task_id, 0)] = model.NewConstant(1)

        job_ends.append(previous_end)

    # Create machines constraints.
    for machine_id in all_machines:
        intervals = intervals_per_resources[machine_id]
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)

    # Makespan objective
    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, job_ends)
    model.Minimize(makespan)

    # Solve model.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limits
    solution_printer = SolutionPrinter()

    total1 = time.time()
    status = solver.Solve(model, solution_printer)
    total2 = time.time()

    # Print final solution.
    for job_id in all_jobs:
        print('Job %i:' % job_id)
        for task_id in range(len(jobs[job_id])):
            start_value = solver.Value(starts[(job_id, task_id)])
            machine = -1
            duration = -1
            selected = -1
            for alt_id in range(len(jobs[job_id][task_id])):
                if solver.Value(presences[(job_id, task_id, alt_id)]):
                    duration = jobs[job_id][task_id][alt_id][0]
                    machine = jobs[job_id][task_id][alt_id][1]
                    selected = alt_id
            print(
                '  task_%i_%i starts at %i (alt %i, machine %i, duration %i)' %
                (job_id, task_id, start_value, selected, machine, duration))
    #
    # print('Solve status: %s' % solver.StatusName(status))
    # print('Optimal objective value: %i' % solver.ObjectiveValue())
    # print('Statistics')
    # print('  - conflicts : %i' % solver.NumConflicts())
    # print('  - branches  : %i' % solver.NumBranches())
    # print('  - wall time : %f s' % solver.WallTime())
    return solver.ObjectiveValue(), total2 - total1

class SolutionPrinter(cp_model.CpSolverSolutionCallback):
    """Print intermediate solutions."""

    def __init__(self):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self.__solution_count = 0

    def on_solution_callback(self):
        self.__solution_count += 1
        # print('Solution %i' % self.__solution_count)

def generate_trans_task(jobs):
    trans_task = {}
    for job_id in range(len(jobs)):
        job = jobs[job_id]
        task_num = len(job)
        for task_id in range(task_num):
            task = job[task_id]
            alt_num = len(task)
            for alt_id in range(alt_num):
                alt = task[alt_id]
                if task_id == 0:
                    trans_task[(job_id, task_id, 0, alt_id)] = (0, alt[1])  # 记录运输任务前后机器
                else:
                    for i in range(len(job[task_id - 1])):
                        prev_alt = job[task_id - 1][i]
                        trans_task[(job_id, task_id, i, alt_id)] = (prev_alt[1], alt[1])
    return trans_task

def fjsp_transport_solver(jobs, num_machines, time_limits, map):
    """
    Solve a flexible jobshop scheduling problem with transportation tasks using OR-Tools.

    :param jobs: A list of processing information for jobs.
    :param num_machines: The number of machines.
    :param time_limits: The time limits for solving the instance.
    :param transport_distances: A (m+1) x (m+1) 2D list representing distances between machines and material areas.
    :param num_vehicles: The number of vehicles available for transportation tasks.
    :return: Objective value of the solved problem, time taken for solving.
    """
    num_jobs = len(jobs)
    all_jobs = range(num_jobs)
    all_machines = range(num_machines)

    map = np.array(map)
    max_distance = max(map.reshape(-1))

    # Model the flexible jobshop problem.
    model = cp_model.CpModel()

    horizon = 0
    for job in jobs:
        for task in job:
            max_task_duration = 0
            for alternative in task:
                duration = alternative[0] + 2 * max_distance
                max_task_duration = max(max_task_duration, duration)
            horizon += max_task_duration

    # print('Horizon = %i' % horizon)

    # Global storage of variables.
    intervals_per_resources = collections.defaultdict(list)
    starts = {}  # indexed by (job_id, task_id).
    presences = {}  # indexed by (job_id, task_id, alt_id).
    job_ends = []
    
    # 运输任务相关的变量
    trans_presences = {} # (job_id, task_id, alt_id, last_alt_id, veh_id)
    # veh_position_presences = {} # (veh_id, job_id, task_id, mch_id)，记录的是每个任务前的位置
    # for veh_id in range(num_vehicles):
    #     for job_id in all_jobs:
    #         veh_position_presences[(veh_id, job_id, 0, 0)] = model.NewConstant(1)

    # Scan the jobs and create the relevant variables and intervals.
    for job_id in all_jobs:
        job = jobs[job_id]
        num_tasks = len(job)
        previous_end = None
        for task_id in range(num_tasks):
            task = job[task_id]

            min_duration = task[0][0]
            max_duration = task[0][0]

            num_alternatives = len(task)
            all_alternatives = range(num_alternatives)

            for alt_id in range(1, num_alternatives):
                alt_duration = task[alt_id][0]
                min_duration = min(min_duration, alt_duration)
                max_duration = max(max_duration, alt_duration)

            # Create main interval for the task.
            suffix_name = '_j%i_t%i' % (job_id, task_id)
            start = model.NewIntVar(0, horizon, 'start' + suffix_name)
            duration = model.NewIntVar(min_duration, max_duration,
                                       'duration' + suffix_name)
            end = model.NewIntVar(0, horizon, 'end' + suffix_name)
            interval = model.NewIntervalVar(start, duration, end,
                                            'interval' + suffix_name)
            
            trans_duration = model.NewIntVar(0, 2 * max_distance, 'trans_duration' + suffix_name)
            
            # 运输任务
            # trans_start = model.NewIntVar(0, horizon, 'trans_start' + suffix_name)
            # trans_duration = model.NewIntVar(0, 2 * max_distance, 'trans_duration' + suffix_name)
            # trans_end = model.NewIntVar(0, horizon, 'trans_end' + suffix_name)
            # trans_interval = model.NewIntervalVar(start, duration, end, 'trans_interval' + suffix_name)

            # Store the start for the solution.
            starts[(job_id, task_id)] = start

            # Add precedence with previous task in the same job.
            if previous_end is not None:
                # model.Add(trans_start >= previous_end)
                model.Add(start >= previous_end + trans_duration)
            else:
                model.Add(start >= trans_duration)
            # model.Add(start >= trans_end)
            previous_end = end
            
            # Create alternative intervals.
            if num_alternatives > 1:
                l_presences = []
                for alt_id in all_alternatives:
                    alt_suffix = '_j%i_t%i_a%i' % (job_id, task_id, alt_id)
                    l_presence = model.NewBoolVar('presence' + alt_suffix)
                    l_start = model.NewIntVar(0, horizon, 'start' + alt_suffix)
                    l_duration = task[alt_id][0]
                    l_end = model.NewIntVar(0, horizon, 'end' + alt_suffix)
                    l_interval = model.NewOptionalIntervalVar(
                        l_start, l_duration, l_end, l_presence,
                        'interval' + alt_suffix)
                    l_presences.append(l_presence)

                    # Link the master variables with the local ones.
                    model.Add(start == l_start).OnlyEnforceIf(l_presence)
                    model.Add(duration == l_duration).OnlyEnforceIf(l_presence)
                    model.Add(end == l_end).OnlyEnforceIf(l_presence)

                    # Add the local interval to the right machine.
                    intervals_per_resources[task[alt_id][1]].append(l_interval)

                    # Store the presences for the solution.
                    presences[(job_id, task_id, alt_id)] = l_presence

                    if task_id == 0:
                        tmp_trans_duration = map[0][task[alt_id][1] + 1]
                        model.Add(trans_duration == tmp_trans_duration).OnlyEnforceIf(l_presence)
                    else:
                        for last_alt_id in range(len(job[task_id - 1])):
                            last_alt = job[task_id - 1][last_alt_id]
                            tmp_trans_duration = map[last_alt[1] + 1][task[alt_id][1] + 1]
                            
                            model.Add(trans_duration == tmp_trans_duration).OnlyEnforceIf([presences[(job_id, task_id - 1, last_alt_id)],
                                                                                           l_presence])

                # Select exactly one presence variable.
                model.AddExactlyOne(l_presences)
            else:
                intervals_per_resources[task[0][1]].append(interval)
                presences[(job_id, task_id, 0)] = model.NewConstant(1)
                if task_id == 0:
                    tmp_trans_duration = map[0][task[0][1] + 1]
                    model.Add(trans_duration == tmp_trans_duration)
                else:
                    for last_alt_id in range(len(job[task_id - 1])):
                        last_alt = job[task_id - 1][last_alt_id]
                        tmp_trans_duration = map[last_alt[1] + 1][task[0][1] + 1]
                        model.Add(trans_duration == tmp_trans_duration).OnlyEnforceIf(presences[(job_id, task_id - 1, last_alt_id)])

        job_ends.append(previous_end)

    # Create machines constraints.
    for machine_id in all_machines:
        intervals = intervals_per_resources[machine_id]
        if len(intervals) > 1:
            model.AddNoOverlap(intervals)

    # Makespan objective
    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, job_ends)
    model.Minimize(makespan)

    # Solve model.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limits
    solution_printer = SolutionPrinter()

    total1 = time.time()
    status = solver.Solve(model, solution_printer)
    total2 = time.time()
    print("Successfully found the solution!")
    # for job_id in all_jobs:
    #     print('Job %i:' % job_id)
    #     for task_id in range(len(jobs[job_id])):
    #         start_value = solver.Value(starts[(job_id, task_id)])
    #         machine = -1
    #         duration = -1
    #         selected = -1
    #         for alt_id in range(len(jobs[job_id][task_id])):
    #             if solver.Value(presences[(job_id, task_id, alt_id)]):
    #                 duration = jobs[job_id][task_id][alt_id][0]
    #                 machine = jobs[job_id][task_id][alt_id][1]
    #                 selected = alt_id
    #         print(
    #             '  task_%i_%i starts at %i (alt %i, machine %i, duration %i)' %
    #             (job_id, task_id, start_value, selected, machine, duration))

    return solver.ObjectiveValue(), total2 - total1

def fjspt_solver(jobs, num_machines, time_limits, map, num_agvs):
    num_jobs = len(jobs)

    max_distance = max(map.reshape(-1))
    horizon = 0
    for job in jobs:
        for task in job:
            max_task_duration = 0
            for alternative in task:
                duration = alternative[0] + 2 * max_distance
                max_task_duration = max(max_task_duration, duration)
            horizon += max_task_duration

    model = cp_model.CpModel()

    X = {} # (j, i, m)
    Y = {} # (j1, i1, j2, i2, m)
    Z = {} # (j, i, k)
    W = {} # (j1, i1, j2, i2, k)

    t1 = time.time()
    # 决策变量初始化
    for j in range(num_jobs):
        num_opes = len(jobs[j])
        for i in range(num_opes):
            for m in range(num_machines):
                x = model.NewBoolVar(f'X_{j}_{i}_{m}')
                X[(j, i, m)] = x

                for j2 in range(num_jobs):
                    for i2 in range(len(jobs[j2])):
                        y = model.NewBoolVar(f'Y_{j}_{i}_{j2}_{i2}_{m}')
                        Y[(j, i, j2, i2, m)] = y
            
            for k in range(num_agvs):
                z = model.NewBoolVar(f'Z_{j}_{i}_{k}')
                Z[(j, i, k)] = z

                for j2 in range(num_jobs):
                    for i2 in range(len(jobs[j2])):
                        w = model.NewBoolVar(f'W_{j}_{i}_{j2}_{i2}_{k}')
                        W[(j, i, j2, i2, k)] = w

    Q = {}  # (m)
    H = {}  # (k)
    for m in range(num_machines):
        X_list = []
        for j in range(num_jobs):
            for i in range(len(jobs[j])):
                X_list.append(X[(j, i, m)])
        Q[(m)] = sum(X_list)

    for k in range(num_agvs):
        Z_list = []
        for j in range(num_jobs):
            for i in range(len(jobs[j])):
                Z_list.append(Z[(j, i, k)])
        H[(k)] = sum(Z_list)    
            
    
    # 添加约束1,2,3,5
    for j2 in range(num_jobs):
        for i2 in range(len(jobs[j2])):
            # 1
            comp_mch = []
            for alt in jobs[j2][i2]:
                comp_mch.append(alt[1])
            X_list = []
            for m in comp_mch:
                X_list.append(X[(j2, i2, m)])
            model.AddExactlyOne(X_list)
            # model.Add(sum(X_list) == 1)

            # 2
            Z_list = []
            for k in range(num_agvs):
                Z_list.append(Z[(j2, i2, k)])
            model.AddExactlyOne(Z_list)
            # model.Add(sum(Z_list) == 1)

            # 3
            for m in range(num_machines):
                xy_list = []
                for j1 in range(num_jobs):
                    for i1 in range(len(jobs[j1])):
                        xy = model.NewBoolVar(f'xy_{j1}_{i1}_{j2}_{i2}_{m}')
                        model.AddMultiplicationEquality(xy, [X[(j2, i2, m)], Y[(j1, i1, j2, i2, m)]])
                        xy_list.append(xy)
                model.AddAtMostOne(xy_list)
                # model.Add(sum(xy_list) <= 1)

            # 5
            for k in range(num_agvs):
                zw_list = []
                for j1 in range(num_jobs):
                    for i1 in range(len(jobs[j1])):
                        zw = model.NewBoolVar(f'zw_{j1}_{i1}_{j2}_{i2}_{k}')
                        model.AddMultiplicationEquality(zw, [Z[(j2, i2, k)], W[(j1, i1, j2, i2, k)]])
                        zw_list.append(zw)
                model.AddAtMostOne(zw_list)
                # model.Add(sum(zw_list) <= 1)

    # # 添加约束4
    for m in range(num_machines):
        xxy_list = []
        for j1 in range(num_jobs):
            for i1 in range(len(jobs[j1])):
                for j2 in range(num_jobs):
                    for i2 in range(len(jobs[j2])):
                        xxy = model.NewBoolVar(f'xxy_{j1}_{i1}_{j2}_{i2}_{m}')
                        model.AddMultiplicationEquality(xxy, [X[(j2, i2, m)], Y[(j1, i1, j2, i2, m)], X[(j1, i1, m)]])
                        xxy_list.append(xxy)
        model.Add(sum(xxy_list) == Q[(m)] - 1)

    # # 添加约束6
    for k in range(num_agvs):
        zzw_list = []
        for j1 in range(num_jobs):
            for i1 in range(len(jobs[j1])):
                for j2 in range(num_jobs):
                    for i2 in range(len(jobs[j2])):
                        zzw = model.NewBoolVar(f'zzw_{j1}_{i1}_{j2}_{i2}_{k}')
                        model.AddMultiplicationEquality(zzw, [Z[(j2, i2, k)], W[(j1, i1, j2, i2, k)], Z[(j1, i1, k)]])
                        zzw_list.append(zzw)
        model.Add(sum(zzw_list) == H[(k)] - 1)

    # (j, i)
    Tst_n = {}
    Tet_n = {}
    Tst = {}
    Tet = {}
    Tsp = {}
    Tep = {}
    complete_time = []

    for j2 in range(num_jobs):
        for i2 in range(len(jobs[j2])):
            tst_n = model.NewIntVar(0, horizon, f'tstn_{j2}_{i2}')
            Tst_n[(j2, i2)] = tst_n

            tet_n = model.NewIntVar(0, horizon, f'tetn_{j2}_{i2}')
            Tet_n[(j2, i2)] = tet_n

            tst = model.NewIntVar(0, horizon, f'tst_{j2}_{i2}')
            Tst[(j2, i2)] = tst

            tet = model.NewIntVar(0, horizon, f'tet_{j2}_{i2}')
            Tet[(j2, i2)] = tet

            tsp = model.NewIntVar(0, horizon, f'tsp_{j2}_{i2}')
            Tsp[(j2, i2)] = tsp

            tep = model.NewIntVar(0, horizon, f'tep_{j2}_{i2}')
            Tep[(j2, i2)] = tep

    for j2 in range(num_jobs):
        for i2 in range(len(jobs[j2])):
            # 目标 (8)
            for m3 in range(num_machines):
                pt = 0
                for alts in jobs[j2][i2]:
                    if m3 == alts[1]:
                        pt = alts[0]
                model.Add(Tep[(j2, i2)] == Tsp[(j2, i2)] + pt).OnlyEnforceIf(X[(j2, i2, m3)])
            
            # 目标 (9)
            for j3 in range(num_jobs):
                for i3 in range(len(jobs[j3])):
                    for m3 in range(num_machines):
                        max_value = model.NewIntVar(0, horizon, f'max_{j2}_{i2}_{j3}_{i3}')
                        target = model.NewIntVar(0, horizon, f'target_{j2}_{i2}_{j3}_{i3}')
                        model.Add(target == Tep[(j3, i3)]).OnlyEnforceIf(Y[(j3, i3, j2, i2, m3)])
                        model.AddMaxEquality(max_value, [Tet[(j2, i2)], target])
                        model.Add(Tsp[(j2, i2)] == max_value)

            # 目标 (10) bug
            for m3 in range(num_machines):
                if i2 > 0:
                    for m2 in range(num_machines):
                        for k in range(num_agvs):
                            cond1 = [X[(j2, i2 - 1, m2)], X[(j2, i2, m3)], Z[(j2, i2, k)]]
                            model.Add(Tet[(j2, i2)] == Tst[(j2, i2)] + map[m2 + 1, m3 + 1]).OnlyEnforceIf(cond1)
                else:
                    for k in range(num_agvs):
                        cond1 = [X[(j2, i2, m3)], Z[(j2, i2, k)]]
                        model.Add(Tet[(j2, i2)] == Tst[(j2, i2)] + map[0, m3 + 1]).OnlyEnforceIf(cond1)
            
            # 目标 (11)
            if i2 > 0:
                model.AddMaxEquality(Tst[(j2, i2)], [Tep[(j2, i2 - 1)], Tet_n[(j2, i2)]])
            else:
                model.Add(Tst[(j2, i2)] == Tet_n[(j2, i2)])

            for j1 in range(num_jobs):
                for i1 in range(len(jobs[j1])):
                    # 目标 (13)
                    for k in range(num_agvs):
                        cond2 = [Z[(j1, i1, k)], Z[(j2, i2, k)], W[(j1, i1, j2, i2, k)]]
                        model.Add(Tst_n[(j2, i2)] == Tet[(j1, i1)]).OnlyEnforceIf(cond2)
                        # 目标 (12)
                        for m1 in range(num_machines):
                            for m2 in range(num_machines):
                                if i2 > 0:
                                    cond3 = [X[(j1, i1, m1)], X[(j2, i2 - 1, m2)], Z[(j1, i1, k)], Z[(j2, i2, k)], W[(j1, i1, j2, i2, k)]]
                                    model.Add(Tet_n[(j2, i2)] == Tst_n[(j2, i2)] + map[m1 + 1, m2 + 1]).OnlyEnforceIf(cond3)
                                else:
                                    cond3 = [X[(j1, i1, m1)], Z[(j1, i1, k)], Z[(j2, i2, k)], W[(j1, i1, j2, i2, k)]]
                                    model.Add(Tet_n[(j2, i2)] == Tst_n[(j2, i2)] + map[0, m2 + 1]).OnlyEnforceIf(cond3)

                                                                    
    for j in range(num_jobs):
        last_op = len(jobs[j]) - 1
        complete_time.append(Tep[(j, last_op)])

    makespan = model.NewIntVar(0, horizon, 'makespan')
    model.AddMaxEquality(makespan, complete_time)
    model.Minimize(makespan)

    # Solve model.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limits
    solution_printer = SolutionPrinter()

    
    total1 = time.time()
    status = solver.Solve(model, solution_printer)
    total2 = time.time()
    
    solve_time = total2 - total1

    print(f"Status = {solver.status_name(status)}")
    # print('makespan: ', solver.ObjectiveValue())
    # print('time: ', total2 - total1)

    for j in range(num_jobs):
        for i in range(len(jobs[j])):
            print(f'--------------{j}_{i}-----------------')
            print(f'Tstn_{j}_{i} = {solver.Value(Tst_n[(j, i)])}')
            print(f'Tetn_{j}_{i} = {solver.Value(Tet_n[(j, i)])}')
            print(f'Tst_{j}_{i} = {solver.Value(Tst[(j, i)])}')
            print(f'Tet_{j}_{i} = {solver.Value(Tet[(j, i)])}')
            print(f'Tsp_{j}_{i} = {solver.Value(Tsp[(j, i)])}')
            print(f'Tep_{j}_{i} = {solver.Value(Tep[(j, i)])}')
    # for j2 in range(num_jobs):
    #     for i2 in range(len(jobs[j2])):
    #         print(f'----------------j{j2}_i{i2}-------------------')
    #         for j1 in range(num_jobs):
    #                 for i1 in range(len(jobs[j1])):
    #                     if j1 != j2 or i1 != i2:
    #                         for k in range(num_agvs):
    #                             for m1 in range(num_machines):
    #                                 for m2 in range(num_machines):
    #                                     if i2 > 0:
    #                                         print(solver.Value(X[(j1, i1, m1)]), end=' ')
    #                                         print(solver.Value(X[(j2, i2 - 1, m2)]), end=' ')
    #                                         print(solver.Value(Z[(j1, i1, k)]), end=' ')
    #                                         print(solver.Value(Z[(j2, i2, k)]), end=' ')
    #                                         print(solver.Value(W[(j1, i1, j2, i2, k)]))


    # for k in range(num_agvs):
    #     print('-----------------------------')
    #     for j2 in range(num_jobs):
    #         for i2 in range(len(jobs[j2])):
                
    #             # print(f'Z_{j2}_{i2}_{k} = {solver.Value(Z[(j2, i2, k)])}')
    #             for j1 in range(num_jobs):
    #                 for i1 in range(len(jobs[j1])):
    #                     # print(f'Z_{j1}_{i1}_{k} = {solver.Value(Z[(j1, i1, k)])}')
    #                     print(f'W_{j1}_{i1}_{j2}_{i2}_{k} = {solver.Value(W[(j1, i1, j2, i2, k)])}')

    # for k in range(num_agvs):
    #     print(f'H_{k} = {solver.Value(H[(k)])}')

    # for m in range(num_machines):
    #     print(f'Q_{m} = {solver.Value(Q[(m)])}')
    return solver.ObjectiveValue(), solve_time
    
    

if __name__ == '__main__':

    # jobs = [  # task = (processing_time, machine_id)
    #                     [  # Job 0
    #                         [(3, 0), (1, 1), (5, 2)],  # task 0 with 3 alternatives
    #                         [(2, 0), (4, 1), (6, 2)],  # task 1 with 3 alternatives
    #                         [(2, 0), (3, 1), (1, 2)],  # task 2 with 3 alternatives
    #                     ],
    #                     [  # Job 1
    #                         [(2, 0), (3, 1), (4, 2)],
    #                         [(1, 0), (5, 1), (4, 2)],
    #                         [(2, 0), (1, 1), (4, 2)],
    #                     ],
    #                     [  # Job 2
    #                         [(2, 0), (1, 1), (4, 2)],
    #                         [(2, 0), (3, 1), (4, 2)],
    #                         [(3, 0), (1, 1), (5, 2)],
    #                     ],
    #                     [  # Job 0
    #                         [(3, 0), (1, 1), (5, 2)],  # task 0 with 3 alternatives
    #                         [(2, 0), (4, 1), (6, 2)],  # task 1 with 3 alternatives
    #                         [(2, 0), (3, 1), (1, 2)],  # task 2 with 3 alternatives
    #                     ],
    #                     [  # Job 1
    #                         [(2, 0), (3, 1), (4, 2)],
    #                         [(1, 0), (5, 1), (4, 2)],
    #                         [(2, 0), (1, 1), (4, 2)],
    #                     ],
    #                     [  # Job 2
    #                         [(2, 0), (1, 1), (4, 2)],
    #                         [(2, 0), (3, 1), (4, 2)],
    #                         [(3, 0), (1, 1), (5, 2)],
    #                     ],
    #                 ]

    # num_machines = 3
    # num_agvs = 2
    # time_limits = 300
    # transport_distances = [
    #     [0, 1, 1, 1],
    #     [1, 0, 1, 1],
    #     [1, 1, 0, 1],
    #     [1, 1, 1, 0]
    # ]
    # transport_distances = np.array(transport_distances)
    # obj, solving_time = fjspt_solver(jobs, num_machines, time_limits, transport_distances, num_agvs)

    # print('---------the result of fjspt---------')
    # # objective_value, solving_time = fjsp_transport_solver(jobs, num_machines, time_limits, transport_distances)
    # print("Objective Value:", obj)
    # print("Solving Time:", solving_time)
    # print('\n')
    
    

    solve_instances(config=configs)
