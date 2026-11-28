"""Numba limb, neurons, muscles and afferents; the frozen D physical model."""
import numpy as np
from numba import njit

DT_MS = .1

MODEL = "SpikingNN.Afferents/v3-tensile"

TARGET = -np.pi / 2

ANGLE_LIMIT = np.pi / 2

TRACE_COLUMNS = ('time_s', 'theta_rad', 'omega_rad_s', 'force_flex_N', 'force_ext_N',
                 'V_flex', 'V_ext', 'U_flex', 'U_ext', 'calcium_flex', 'calcium_ext',
                 'Ia_F', 'II_F', 'Ib_F', 'Ia_E', 'II_E', 'Ib_E',
                 'activation_flex', 'activation_ext', 'spike_flex', 'spike_ext',
                 'syn_00', 'syn_01', 'syn_10', 'syn_11', 'applied_torque_Nm')

PARAMETER_NAMES = ('p_v', 'k_v', 'k_dI', 'k_dII', 'k_nI', 'k_nII', 'k_f', 'const_I', 'const_II')

PARAMETERS = (0.6, 6.2, 2.0, 1.5, 0.06, 0.06, 1.0, 0.0, 0.0)


@njit(cache=True, inline="always")
def afferent_values(velocity, length, force, activation, length_threshold,
                    force_threshold, parameters):
    """Evaluate all nonlinear Ia, II and Ib terms for one muscle.

    Parameters
    ----------
    velocity, length, force : float
        Muscle lengthening speed (m/s), length (m), and force (N).
    activation : float
        Hill activation x, not the raw calcium concentration.
    length_threshold, force_threshold : float
        Positive normalization thresholds L_th (m) and F_th (N).
    parameters : tuple of float
        Fixed receptor constants in PARAMETER_NAMES order.

    Returns
    -------
    tuple of float
        Ia, II and Ib responses in library model units. Negative normalized
        speed, stretch and force excess are rectified before evaluation.
    """
    p_v, k_v, k_dI, k_dII, k_nI, k_nII, k_f, const_I, const_II = parameters
    v = max(velocity / length_threshold, 0.)
    d = max((length - length_threshold) / length_threshold, 0.)
    f = max((force - force_threshold) / force_threshold, 0.)
    return (k_v * v**p_v + k_dI * d + k_nI * activation + const_I,
            k_dII * d + k_nII * activation + const_II, k_f * f)


@njit(cache=True)
def initial_state(p, theta_rad, omega_rad_s):
    """Reset the complete physical state without discarding hidden neural variables.

    State layout: q=0, omega=1, V=2:4, U=4:6, synapses=6:10,
    spikes=10:12, calcium=12:14, forces=14:16, afferents=16:22,
    activation=22:24, torque=24. The internal q includes the library offset.
    """
    state = np.zeros(25)
    state[0], state[1] = TARGET + theta_rad, omega_rad_s
    state[2:4], state[4:6] = p[4:6], p[4:6] * p[2:4]
    return state


@njit(cache=True, inline="always")
def physical_step(p, mechanics, receptors, state, currents):
    """Advance the complete state in place by 0.1 ms using two applied currents.

    Both spike outputs remain from the previous step until both neurons have
    updated. Afferents are evaluated after mechanics and feed the following
    neural step, matching the original library update order.
    """
    dt_ms = DT_MS
    mass, length, viscosity, gravity = mechanics
    a1, a2 = p[46], p[47]
    inertia = mass * length**2 / 3
    output0, output1 = 0., 0.
    for i in range(2):
        feedback = 0.
        for j in range(6):
            feedback += p[30+6*i+j] * state[16+j]
        current = currents[i] + feedback
        v, u = state[2+i], state[4+i]
        if v >= 30:
            new_v, new_u = p[4+i], u + p[6+i]
        else:
            new_v = v + dt_ms * (.04*v**2 + 5*v + 140 - u + current + (state[6+2*i] + state[7+2*i]))
            new_u = u + dt_ms * p[i] * (p[2+i]*v - u)
        for j in range(2):
            index = 6+2*i+j
            state[index] += dt_ms * (-state[index]*(1/p[12+2*i+j]) + p[8+2*i+j]*state[10+j])
        state[2+i], state[4+i] = 31. if new_v >= 30 else new_v, new_u
        if i == 0:
            output0 = 30. if new_v >= 30 else 0.
        else:
            output1 = 30. if new_v >= 30 else 0.
    state[10], state[11] = output0, output1
    for i in range(2):
        k = 16+7*i
        drive = p[48+2*i]*state[10] + p[49+2*i]*state[11]
        state[12+i] += dt_ms * (p[k]*drive - state[12+i]*(1/p[k+3]))
        state[22+i] = state[12+i]**p[k+5] / (state[12+i]**p[k+5] + p[k+6]**p[k+5])
        state[14+i] += dt_ms * (p[k+2]*p[k+1]*state[22+i] - state[14+i]*(1/p[k+4]))
    q, omega = state[0], state[1]
    lf = np.sqrt(a1*a1 + a2*a2 - 2*a1*a2*np.cos(q))
    le = np.sqrt(a1*a1 + a2*a2 - 2*a1*a2*np.cos(np.pi-q))
    hf, he = a1*a2*np.sin(q)/lf, a1*a2*np.sin(np.pi-q)/le
    # Positive tension shortens a tendon: M_i = -F_i * dL_i/dq.
    torque = -state[14]*hf + state[15]*he
    next_omega = omega + .001*dt_ms * (.5*gravity*mass*length*np.cos(q) - viscosity*omega + torque)/inertia
    q += .001*dt_ms * omega
    omega = next_omega
    state[0], state[1], state[24] = q, omega, torque
    lf = np.sqrt(a1*a1 + a2*a2 - 2*a1*a2*np.cos(q))
    le = np.sqrt(a1*a1 + a2*a2 - 2*a1*a2*np.cos(np.pi-q))
    vf = a1*a2*np.sin(q)/lf * omega
    ve = -a1*a2*np.sin(np.pi-q)/le * omega
    for i in range(2):
        size, velocity = (lf, vf) if i == 0 else (le, ve)
        state[16+3*i], state[17+3*i], state[18+3*i] = afferent_values(
            velocity, size, state[14+i], state[22+i], p[42+i], p[44+i], receptors)


@njit(cache=True, inline="always")
def write_state(row, state, time_s):
    """Write one state into the existing public 26-column trace layout."""
    row[0], row[1], row[2] = time_s, state[0]-TARGET, state[1]
    row[3:5], row[5:7], row[7:9] = state[14:16], state[2:4], state[4:6]
    row[9:11], row[11:17], row[17:19] = state[12:14], state[16:22], state[22:24]
    row[19:21], row[21:25], row[25] = state[10:12], state[6:10], state[24]
