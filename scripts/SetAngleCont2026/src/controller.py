"""Stateful public API: change the requested angle without resetting dynamics."""
import numpy as np
from .genome import load_solution
from .dynamics import initial_state, write_state
from .trajectory import DT_S, command_currents, step_count, stream

class AngleController:
    """Continuously simulate the limb driven by a desired angle in degrees.

    ``step`` advances one 0.1 ms step; ``advance`` holds a command for a block.
    Both preserve neurons, synapses, calcium, muscle force, afferents and limb
    state. Only ``reset`` discards the history. The target is a command, not a
    guarantee that the actual limb angle equals it. This is a simulation input
    interface, not a hard real-time hardware scheduler.

    Parameters
    ----------
    genome_path : path-like
        A self-contained D trajectory genome.
    initial_angle_deg, initial_velocity_rad_s : float
        Initial limb angle relative to the unstable vertical and angular speed.
    target_angle_deg : float
        Desired angle within the genome's command domain (legacy +/-45,
        transferred A/B/C controllers +/-50 degrees).
    current_tau_s : float, optional
        First-order current smoothing time; zero applies commands immediately.
        By default use the saved D setting.
    """

    def __init__(self, genome_path, *, initial_angle_deg=0., initial_velocity_rad_s=0.,
                 target_angle_deg=0., current_tau_s=None):
        """Load a portable solution and explicitly initialize all dynamic state."""
        cfg, self._physical, self._coefficients, saved_tau, _ = load_solution(genome_path)
        self._target_limit=float(cfg.data['trajectory'].get('angle_limit_deg',45.))
        if not 0<self._target_limit<90:raise ValueError('Invalid target angle limit')
        self._mechanics = cfg.mechanics.copy()
        self._tau = saved_tau if current_tau_s is None else float(current_tau_s)
        if not np.isfinite(self._tau) or self._tau < 0:
            raise ValueError('current_tau_s must be finite and nonnegative')
        self.reset(initial_angle_deg, initial_velocity_rad_s, target_angle_deg)

    @property
    def target_angle_deg(self):
        """Return the desired angle; assigning it never resets physical state."""
        return self._target

    @target_angle_deg.setter
    def target_angle_deg(self, value):
        """Accept a finite desired angle inside the calibrated command domain."""
        value = float(value)
        if not np.isfinite(value) or abs(value) > self._target_limit:
            raise ValueError(f'target_angle_deg must be inside +/-{self._target_limit:g} degrees')
        self._target = value

    def reset(self, initial_angle_deg=0., initial_velocity_rad_s=0., target_angle_deg=0.):
        """Reset once; initialize filtered currents at the initial target command."""
        if (not np.isfinite([initial_angle_deg, initial_velocity_rad_s]).all()
                or abs(initial_angle_deg) >= 90):
            raise ValueError('Initial state must be finite and strictly inside +/-90 degrees')
        self.target_angle_deg = target_angle_deg
        self._state = initial_state(self._physical, np.deg2rad(initial_angle_deg), initial_velocity_rad_s)
        self._current = command_currents(self._coefficients, np.deg2rad(self._target))
        self._steps, self._failure = 0, 0
        return self.snapshot()

    def snapshot(self):
        """Return copied observations; editing them cannot mutate the simulator."""
        row = np.zeros(26)
        write_state(row, self._state, self._steps*DT_S)
        return dict(time_s=float(row[0]), target_angle_deg=self._target,
                    angle_deg=float(np.rad2deg(row[1])), velocity_rad_s=float(row[2]),
                    input_currents=self._current.copy(), membrane_mV=row[5:7].copy(),
                    recovery=row[7:9].copy(), force_N=row[3:5].copy(), calcium=row[9:11].copy(),
                    afferents=row[11:17].copy(), activation=row[17:19].copy(),
                    synapses=row[21:25].reshape(2, 2).copy(),
                    failure=('none', 'fall', 'nonfinite')[self._failure])

    def step(self, target_angle_deg=None):
        """Apply an optional new angle command and advance exactly 0.1 ms."""
        return self.advance(target_angle_deg, DT_S)

    def advance(self, target_angle_deg=None, duration_s=.01):
        """Hold a desired angle for duration_s seconds without resetting state.

        A fall or numerical failure stops integration and is reported in the
        snapshot. Further calls require an explicit reset. Timing refers to
        simulated time; the caller controls wall-clock command delivery.
        """
        steps = step_count(duration_s)
        if self._failure:
            raise RuntimeError('Simulation stopped; call reset before advancing again')
        if target_angle_deg is not None:
            self.target_angle_deg = target_angle_deg
        reference = np.zeros((steps+1, 2))
        reference[:, 0] = np.deg2rad(self._target)
        result = stream(self._physical, self._coefficients, self._mechanics,
                        self._state, self._current, reference, self._tau, 0, 0, self._steps)
        self._steps += result[4]
        self._failure = result[5]
        return self.snapshot()

    def advance_trace(self, target_angle_deg=None, duration_s=.01, stride=1):
        """Advance a held command and return trace/currents without losing spikes.

        Use stride=1 for all 0.1 ms samples. Subsequent blocks include their
        initial boundary sample; discard trace[0] when concatenating blocks.
        """
        steps = step_count(duration_s)
        if type(stride) is not int or stride < 1:
            raise ValueError('stride must be a positive integer')
        if self._failure:
            raise RuntimeError('Simulation stopped; call reset before advancing again')
        if target_angle_deg is not None:
            self.target_angle_deg = target_angle_deg
        reference = np.zeros((steps+1,2))
        reference[:,0] = np.deg2rad(self._target)
        result = stream(self._physical,self._coefficients,self._mechanics,self._state,self._current,
                        reference,self._tau,0,stride,self._steps)
        self._steps += result[4]
        self._failure = result[5]
        return dict(trace=result[1],commands=result[2],reference=reference[result[3]],
                    snapshot=self.snapshot())
