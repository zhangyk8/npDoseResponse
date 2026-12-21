#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Description: List the array task IDs whose output files are missing, in the format of
the Slurm option "--array", so that failed or timed-out tasks can be resubmitted. The
function CollectOutputs is also used by the synthesis scripts to load the outputs.

Usage: python Check_Missing_Jobs.py file_pattern num_jobs
    where "{}" in file_pattern is replaced by the task ID, e.g.,
    python Check_Missing_Jobs.py './Results_New/Coverage_band_quad_n1000_{}.dat' 500
    python Check_Missing_Jobs.py './Results_New/Hetero_Eff_hetero_Bootstrap_{}_n5000.dat' 1000
"""

import os
import sys
import pickle
import numpy as np

#=======================================================================================#

def MissingIDs(file_pattern, num_jobs):
    '''
    Return the task IDs in {1,...,num_jobs} whose output files do not exist.
    '''
    return [i for i in range(1, num_jobs+1) if not os.path.exists(file_pattern.format(i))]


def ArrayString(ids):
    '''
    Compress a sorted list of IDs into the Slurm array format, e.g., [1,2,3,7] -> "1-3,7".
    '''
    if len(ids) == 0:
        return ""
    ranges = []
    start = prev = ids[0]
    for i in ids[1:]:
        if i == prev + 1:
            prev = i
            continue
        ranges.append(str(start) if start == prev else str(start)+"-"+str(prev))
        start = prev = i
    ranges.append(str(start) if start == prev else str(start)+"-"+str(prev))
    return ",".join(ranges)


def CollectOutputs(file_pattern, num_jobs, n_first, first_in_all=False):
    '''
    Load the outputs of array tasks 1,...,num_jobs, where "{}" in file_pattern is replaced 
    by the task ID and the output of task 1 starts with n_first estimates on the original data.
    Missing outputs are skipped.
    
    Parameters
    ----------
        first_in_all: boolean
            The indicator of whether the outputs of all tasks (not only task 1) start 
            with the n_first estimates on the original data. (Default: first_in_all=False.)
    
    Return
    ----------
        est: list
            The n_first estimates on the original data.
        boot_arr: list of arrays
            The stacked bootstrap estimates, where each array has the bootstrap 
            replicates along its first axis.
        missing: list
            The task IDs whose outputs are missing.
    (Return None if the output of task 1 is missing.)
    '''
    if not os.path.exists(file_pattern.format(1)):
        return None
    boot = []
    missing = []
    for i in range(1, num_jobs+1):
        try:
            with open(file_pattern.format(i), "rb") as file:
                res = pickle.load(file)
        except FileNotFoundError:
            missing.append(i)
            continue
        if i == 1:
            est = list(res[:n_first])
        if i == 1 or first_in_all:
            res = res[n_first:]
        boot.append(res)
    boot_arr = [np.array([res[k] for res in boot]) for k in range(len(boot[0]))]
    return est, boot_arr, missing


if __name__ == "__main__":
    file_pattern = sys.argv[1]
    num_jobs = int(sys.argv[2])
    ids = MissingIDs(file_pattern, num_jobs)
    print(str(len(ids))+" of "+str(num_jobs)+" output files are missing.")
    if len(ids) > 0:
        print("Resubmit with: sbatch --array="+ArrayString(ids)+" <script>.sbatch")
