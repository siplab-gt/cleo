from cleo.imaging.sensors import NullExcitation
import pytest
import quantities as pq
from brian2 import (
    Network,
    NeuronGroup,
    StateMonitor,
    defaultclock,
    meter,
    mm2,
    mwatt,
    ms,
    np,
    um,
    second,
)

import cleo
from cleo.coords import assign_coords_rand_rect_prism, assign_xyz
from cleo.imaging.scope import Scope, target_neurons_in_plane
from cleo.imaging import (
    Sensor,
    # UniformGaussianNoise,
    gcamp6f,
)

from cleo.opto.opsin_library import chr2_4s

opsin = chr2_4s()


def test_scope():
    scope = Scope(
        focus_depth=200 * um,
        img_width=500 * um,
        sensor=gcamp6f(),
    )
    assert np.all(scope.direction == [0, 0, 1])
    assert np.all(scope.location == [0, 0, 0] * um)

    ng = NeuronGroup(100, "dv/dt = -v / (10*ms) : 1", threshold="v > 1")
    assign_xyz(ng, 0, 0, 0)
    ng.z[0:40] = 200 * um
    ng.z[40:75] = 300 * um
    ng.z[75:] = 400 * um

    sim = cleo.CLSimulator(Network(ng))

    # injection with depth defined equivalent to getting plane targets separately
    sim.inject(scope, ng)
    i_targets, noise_focus_factor, focus_coords = scope.target_neurons_in_plane(ng)
    assert np.all(scope.i_targets_per_injct[0] == i_targets)
    assert np.all(
        scope.sigma_per_injct[0] == noise_focus_factor * scope.sensor.sigma_noise
    )
    assert focus_coords.shape == (len(i_targets), 3)
    i_targets, noise_focus_factor, focus_coords = target_neurons_in_plane(
        ng,
        scope.focus_depth,
        scope.img_width,
        scope.location,
        scope.direction,
        scope.soma_radius,
    )
    assert np.all(scope.i_targets_per_injct[0] == i_targets)
    assert np.all(
        scope.sigma_per_injct[0] == noise_focus_factor * scope.sensor.sigma_noise
    )
    assert focus_coords.shape == (len(i_targets), 3)

    # got all neurons in first layer, max signal strength
    assert len(i_targets) == 40
    assert np.all(noise_focus_factor == 1)

    sim.inject(scope, ng, focus_depth=300 * um)
    assert len(scope.i_targets_per_injct[1]) == 35

    sim.inject(scope, ng, focus_depth=None, i_targets=range(75, 80), sigma_noise=0.5)
    assert len(scope.sigma_per_injct[2]) == 5
    assert np.all(scope.sigma_per_injct[2] == 0.5)

    custom_sigma = np.linspace(0.1, 0.5, 6)
    sim.inject(
        scope, ng, focus_depth=None, i_targets=range(80, 86), sigma_noise=custom_sigma
    )
    assert np.all(scope.sigma_per_injct[3] == custom_sigma)

    with pytest.raises(ValueError):
        # can't specify both i_targets and focus_depth
        sim.inject(scope, ng, focus_depth=200 * um, i_targets=range(86, 90))

    scope.inject_sensor_for_targets()


def test_target_neurons_in_plane(rand_seed):
    rng = np.random.default_rng(rand_seed)
    focus_depth, img_width = 200 * um, 200 * um
    ng = NeuronGroup(500, "dv/dt = -v / (10*ms) : 1")
    assign_coords_rand_rect_prism(ng, [-0.2, 0.2], [-0.2, 0.2], [0.1, 0.3])
    # snr_focus_factor decreases with distance from plane
    i_targets, noise_focus_factor, focus_coords = target_neurons_in_plane(
        ng, focus_depth, img_width
    )
    assert np.all(
        np.diff(noise_focus_factor[np.argsort(np.abs(ng.z[i_targets] - focus_depth))])
        >= 0
    )
    assert len(i_targets) < ng.N
    assert np.all(noise_focus_factor < np.inf)
    assert focus_coords.shape == (len(i_targets), 3)

    # noise_focus_factor stays same along plane
    ng.z = focus_depth
    i_targets, noise_focus_factor, focus_coords = target_neurons_in_plane(
        ng, focus_depth, img_width
    )
    assert np.all(np.diff(noise_focus_factor) == 0)
    # neurons outside image not collected
    assert np.sum(np.sqrt(ng.x**2 + ng.y**2) < img_width / 2) == len(i_targets)

    # noise_focus_factor (nff) smaller for bigger soma
    ng.z = rng.uniform(focus_depth / um - 30, focus_depth / um + 30, ng.N) * um
    i_targets, nff, cop = target_neurons_in_plane(ng, focus_depth, img_width)
    i_targets_bigger, nff_bigger, cop_bigger = target_neurons_in_plane(
        ng, focus_depth, img_width, soma_radius=20 * um
    )
    assert len(i_targets_bigger) > len(i_targets)
    assert np.all(nff_bigger[np.isin(i_targets_bigger, i_targets)] < nff)

    # nff smaller for membrane than cytoplasm
    # (counterintuitive since the overall SNR should be stronger,
    #  but the dropoff is faster for circumference than area of
    #  the cross-section of a sphere)
    i_targets_membrane, nff_membrane, _ = target_neurons_in_plane(
        ng, focus_depth, img_width, sensor_location="membrane"
    )
    assert np.all(nff_membrane[np.isin(i_targets_membrane, i_targets)] < nff)
    assert len(i_targets_membrane) == len(i_targets)  # since 0 is cutoff

    # TODO: random rotations


@pytest.mark.parametrize("regular", [True, False])
def test_scope_to_neo(regular):
    scope = Scope(
        focus_depth=200 * um,
        img_width=500 * um,
        sensor=gcamp6f(),
    )
    scope.t = [1, 2, 3, 4 + regular * 0.1] * ms
    scope.dFF = [[0, 1, 2], [2, 3, 4], [4, 5, 6], [9, 8, 7]]

    sig = scope.to_neo()
    assert np.all(sig.times / pq.ms == scope.t / ms)
    assert np.all(sig == scope.dFF)

    assert sig.annotations["sensor"] == scope.sensor.name
    assert np.all(sig.annotations["scope_direction"] == scope.direction)
    assert np.all(sig.annotations["scope_location"] == scope.location)
    assert sig.annotations["focus_depth"] / pq.um == scope.focus_depth / um
    assert sig.annotations["img_width"] / pq.um == scope.img_width / um

    for key in ["dFF_1AP", "x", "y", "z", "i_roi"]:
        assert key not in sig.array_annotations

    scope.i_targets_per_injct = [[0, 1], [2]]
    scope.focus_coords_per_injct = [[[1, 2, 3], [4, 5, 6]] * um, [[7, 8, 9]] * um]
    scope.rho_rel_per_injct = [[0.9, 0.8], [0.7]]
    sig = scope.to_neo()

    print(sig.array_annotations)
    assert np.all(sig.array_annotations["dFF_1AP"] == scope.dFF_1AP)
    assert np.all(sig.array_annotations["x"] / pq.um == scope.focus_coords[:, 0] / um)
    assert np.all(sig.array_annotations["y"] / pq.um == scope.focus_coords[:, 1] / um)
    assert np.all(sig.array_annotations["z"] / pq.um == scope.focus_coords[:, 2] / um)
    assert np.all(sig.array_annotations["i_roi"] == np.arange(scope.n))


def test_imaging_light_pulse_width_and_power_scale():
    """Raster scanning is modeled as one wider, dimmer pulse per frame instead of
    simulating each scan line. Run one scan period and check that:

    1. the light is on for ``scope.dwell_time``
    2. while on, irradiance is scaled by duty = d_cell / L_fov, so the average
       light delivered per frame matches a laser that only crosses the soma
       part of the time.
    """
    scope = Scope(focus_depth=200 * um, img_width=500 * um, sensor=gcamp6f())
    ng = NeuronGroup(
        100,
        """dv/dt = (Iopto * ohm - v) / (10*ms) : volt
    Iopto : amp""",
        threshold="v > 1*volt",
        method="euler",
    )
    assign_xyz(ng, 0, 0, 0)
    ng.z[0:40] = 200 * um

    sim = cleo.CLSimulator(Network(ng))
    opsin = chr2_4s()
    sim.inject(scope, ng)
    sim.inject(opsin, ng)
    scope.inject_imaging_light_for_targets(wavelength=473e-9 * meter)
    light = scope.imaging_light
    light.update(1 * mwatt / mm2)

    mon = StateMonitor(opsin.light_agg_ngs[ng.name], "Irr", record=[0])
    sim.network.add(mon)
    sim.run((1 / scope.scan_freq) * second)

    irr = mon.Irr[0] / (mwatt / mm2)
    dt = defaultclock.dt
    on = irr > 0
    assert on.any()

    # pulse lasts as long as the dwell time (within one timestep)
    assert np.isclose(
        on.sum() * dt / second, scope.dwell_time / second, atol=dt / second
    )

    # irradiance while on is the unscaled value times duty = d_cell / L_fov
    syn = list(sim.registry.light_prop_syns.values())[0]
    unscaled = light.source.Irr0[0] * syn.T[0, 0] * syn.epsilon[0, 0] / (mwatt / mm2)
    duty = 2 * scope.soma_radius / scope.img_width
    assert np.isclose(irr.max(), duty * unscaled, rtol=1e-6)


if __name__ == "__main__":
    pytest.main(["-s", "--disable-warnings", __file__])


def test_fluorescence_noise_variance():
    """Check that laser power changes variance in generated fluorescence."""
    ng = NeuronGroup(1, "dv/dt = -v / (10*ms) : 1", threshold="v > 1")
    assign_xyz(ng, 0, 0, 0)
    sim = cleo.CLSimulator(Network(ng))

    scope = Scope(
        sensor=gcamp6f(light_dependent=True),
        img_width=500 * um,
        soma_radius=10 * um,
        laser_power=5.0,
        frequency=30.0,
        flyback_time=0.001,
        reference_power=10.0,
        reference_dwell=0.001,
    )

    scope.sensor.exc_model = NullExcitation()
    scope.sensor.__attrs_post_init__()
    sim.inject(scope, ng, focus_depth=None, i_targets=[0])
    scope.inject_sensor_for_targets()

    from cleo.utilities import rng
    from copy import deepcopy

    samples = {}

    # Keep the underlying fluorescence signal fixed.
    original_state = deepcopy(rng.bit_generator.state)
    try:
        for power in (5.0, 20.0):
            rng.bit_generator.state = np.random.default_rng(42).bit_generator.state
            scope.laser_power = power
            samples[power] = np.array(
                [scope.get_state()[0] for _ in range(50)]
            )
    finally:
        rng.bit_generator.state = original_state

    variance_low = np.var(samples[5.0], ddof=1)
    variance_high = np.var(samples[20.0], ddof=1)

    print(f"\nPower 5 variance: {variance_low:.6f}")
    print(f"Power 20 variance: {variance_high:.6f}")
    print(f"Variance ratio: {variance_low / variance_high:.3f}")

    assert variance_low > variance_high
    # Compare measured variance with the Hill model prediction.
    def hill(power):
        return power**2 / (power**2 + 10.0**2)

    expected_ratio = hill(20.0) / hill(5.0)
    measured_ratio = variance_low / variance_high

    print(f"Expected variance ratio: {expected_ratio:.3f}")
    print(f"Measured variance ratio: {measured_ratio:.3f}")

    assert np.isclose(measured_ratio, expected_ratio, rtol=0.15)
