import time
import timeout_decorator
from itertools import chain, combinations
import subprocess
import re
import os


def rf_sufficient_explanation_test(tree_dic, rf_dic, n_explanations_str):
    exp_dir = 'tree_asp/tmp/rf'
    suf_dir = 'tree_asp/asp_encoding/rf_suff.lp'
    minimal_subset_dir = 'tree_asp/asp_encoding/suf_subset_minimal.lp'

    tmp_subset_file = os.path.join(exp_dir,'subsets.txt')
    tmp_minimal_file = os.path.join(exp_dir,'candidate_minimal_subsets.txt')

    keys = list(tree_dic.keys())
    subsets = [[]]
    candidate_suf_ex = []
    candidate_suf_asp = []
    red_literal = []
    
    for key in keys:
        subsets += [existing_subset + [key] for existing_subset in subsets]
    subsets = [subset for subset in subsets if subset]
    print(len(subsets))

    suf_start_time = time.time()
    
    for idx, literal_list in enumerate(subsets):
        with open(tmp_subset_file, 'w') as file:
            line = '.'.join([f'literal({element})' for element in literal_list]) + '.'
            file.write(line)

        o = subprocess.run(['clingo',
                            rf_dic,
                            tmp_subset_file,
                            suf_dir,
                            '0',
                            '--parallel-mode=8,split',
                            '--enum-mod=domRec'
                            ], capture_output=True, timeout=5, text=True)

        lines = o.stdout.split('\n')
        is_true = all(lines[i + 1].strip() == 'true' for i, line in enumerate(lines) if line.startswith('Answer:'))
        
        if is_true:
            candidate_suf_ex.append(literal_list)

    for index, sublist in enumerate(candidate_suf_ex):
        for item in sublist:
            candidate_suf_asp.append(f"literal_set({index},{item}).")
        candidate_suf_asp.append(f"literal_set_size({index},{len(sublist)}).")
    candidate_suf_asp_str = '\n'.join(candidate_suf_asp)
    
    with open(tmp_minimal_file, 'w') as file:
        file.write(candidate_suf_asp_str)

    try:
        o = subprocess.run(['clingo',
                            tmp_minimal_file,
                            minimal_subset_dir,
                            n_explanations_str,
                            '--parallel-mode=8,split',
                            '--enum-mod=domRec'
                            ], capture_output=True, timeout=5, text=True)
        clingo_completed = True
    except subprocess.TimeoutExpired:
        clingo_completed = False

    if clingo_completed:
        valid_numbers = re.findall(r"valid\((\d+)\)", o.stdout)
        valid_numbers = [int(num) for num in valid_numbers]

        for i in valid_numbers:
            red_literal.append(candidate_suf_ex[i])

        suf_ex = [[key for key in tree_dic.keys() if key not in sublist] for sublist in red_literal]

        suf_end_time = time.time()
        suf_total_time = suf_end_time - suf_start_time

        suf_str = [[tree_dic[idx] for idx in sub_list] for sub_list in suf_ex]
    else:
        suf_str = []
        suf_total_time = 60

    return suf_str, suf_total_time