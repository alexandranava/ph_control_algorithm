import numpy as np

def saturated_proportional_controller(radius, target=1.0, T0=2.5, K=5, phi=0.2):
    s = radius - target
    pulse_length = T0 - K * np.clip(s / phi, -1, 1)

    return np.clip(pulse_length, 0, 60)

def update_gains(e, kappa1, kappa2, rho1, rho2):

    if e > 0:
        K = kappa1
        rho = rho1
    else:
        K = kappa2
        rho = rho2

    return K, rho

def initialize_smc_1(K, rho, max_pulse, target=1.0):

    Amax = max_pulse / 2
    mu = -1

    u = 0.0
    v_prev = 0.0
    e_prev = None

    def controller(radius, dt):

        nonlocal u, v_prev, e_prev

        e = radius - target
        
        de = 0 if e_prev is None else (e - e_prev) / dt

        s = K * e + de

        v = mu * rho * np.sign(s * Amax * np.cos(u))

        u += dt * (v + v_prev) / 2

        pulse_length = Amax * (1 + np.sin(u))

        e_prev = e
        v_prev = v

        return pulse_length

    return controller

def initialize_smc(kappa1, kappa2, rho1, rho2, max_pulse, target=1.0, initial_pulse = 0.5):

    Amax = max_pulse / 2
    mu = -1

    u = np.arcsin(2 * initial_pulse / max_pulse - 1)
    v_prev = 0.0
    e_prev = None

    def controller(radius, dt):

        nonlocal u, v_prev, e_prev

        e = radius - target

        # Algorithm 1: gain selection
        K, rho = update_gains(e, kappa1, kappa2, rho1, rho2)

        # Algorithm 2: sliding mode control
        de = 0 if e_prev is None else (e - e_prev) / dt

        s = K * e + de

        v = mu * rho * np.sign(s * Amax * np.cos(u))

        u += dt * (v + v_prev) / 2

        pulse_length = Amax * (1 + np.sin(u))

        e_prev = e
        v_prev = v

        return pulse_length

    return controller