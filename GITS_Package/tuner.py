import numpy as np


def tau_tuner(i, order_ratio_sim, taus, gamma_0):
    error_tau = taus[1]  # error for each step
    c_max = taus[2]  # maximum step length/initial step length
    c_min = taus[3]  # minimum step length/initial step length
    tau_fix = taus[4]  # fixed time step length
    if i == 0:  # the first step
        if order_ratio_sim != 0:
            gamma_0 = order_ratio_sim
        else:
            gamma_0 = error_tau / tau_fix * (c_max - 1) / c_max
    tau_b = gamma_0 / (c_max - 1)
    tau_0 = error_tau / (gamma_0 + tau_b)
    tau = error_tau / (order_ratio_sim + tau_b)
    if tau < c_min * tau_0:  ## 限制最小步长
        tau = c_min * tau_0
    return(tau,gamma_0)

def tau_tuner_2(i, order_ratio_sim, taus, gamma_0):
    error_tau = taus[1]  # max error  for each step
    c_max = taus[2]  # maximum step length/initial step length
    tau_min = taus[3]  # minimum step length
    tau_fix = taus[4]  # fixed time step length
    if i == 0:  # the first step
        if order_ratio_sim != 0:
            gamma_0 = order_ratio_sim
        else:
            gamma_0 = error_tau / tau_fix * (c_max - 1) / c_max
    gamma_b = gamma_0 / (c_max - 1)
    tau = error_tau / (order_ratio_sim + gamma_b)
    if tau < tau_min:  ## 限制最小步长
        tau = tau_min
    return(tau,gamma_0)

def calcu_tau(residual_error, residual_2th_order, varep_max):
    bold_ep = residual_error
    bold_ep_p = residual_2th_order / 2
    tau = ( np.sqrt( bold_ep**2 + 4 * bold_ep_p * varep_max ) - bold_ep ) / ( 2 * bold_ep_p )
    return tau

def tau_tuner_v6_1(i, order_ratio_sim, taus, gamma_0):
    error_tau = taus[1]  # max error  for each step
    c_max = taus[2]  # maximum step length/initial step length
    tau_min = taus[3]  # minimum step length
    tau_fix = taus[4]  # fixed time step length
    if i == 1:  # the first step
        if order_ratio_sim != 0:
            gamma_0 = order_ratio_sim
        else:
            gamma_0 = error_tau / tau_fix * (c_max - 1) / c_max
    gamma_b = gamma_0 / (c_max - 1)
    tau = error_tau / (order_ratio_sim + gamma_b)
    if tau < tau_min:  ## 限制最小步长
        tau = tau_min
    return(tau,gamma_0)

