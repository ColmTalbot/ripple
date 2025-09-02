import jax

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import jax.numpy as jnp

from ripplegw.waveforms import IMRPhenomT

import lal
import lalsimulation

params = (35.0, 30.0, 0.99, -0.99)

hp, hc = lalsimulation.SimInspiralChooseTDWaveform(
    params[0] * lal.MSUN_SI,
    params[1] * lal.MSUN_SI,
    0.0, 0.0, params[2],
    0.0, 0.0, params[3],
    100 * lal.PC_SI,
    0.0, 0.0, 0.0, 0.0, 0.0, 1 / 2048, 20.0, 20.0,
    None, lalsimulation.IMRPhenomT,
)
times = jnp.arange(len(hp.data.data)) / 2048
times -= times[jnp.argmax(hp.data.data**2 + hc.data.data**2)]

freqs = times
# freqs = jnp.linspace(-0.5, 0.1, 2000, endpoint=False)
phi = IMRPhenomT.IMRPhenomTPhase(freqs, params, 0.0)
amp = IMRPhenomT.IMRPhenomTAmp(freqs, params)
hoff = amp * jnp.exp(-1j * phi)

import time
start = time.time()
for _ in range(100):
    phi = IMRPhenomT.IMRPhenomTPhase(freqs, params, 0.0)
    amp = IMRPhenomT.IMRPhenomTAmp(freqs, params)
    hoff = amp * jnp.exp(-1j * phi)
    hoff.block_until_ready()
print((time.time() - start) / 100)

scale = max(abs(hoff)) / max(abs(hp.data.data**2 + hc.data.data**2)**0.5)
print(scale)

plt.plot(freqs, jnp.abs(hoff))
plt.plot(freqs, hoff.real)
plt.plot(freqs, hoff.imag)
plt.plot(times, abs(hp.data.data**2 + hc.data.data**2)**0.5)
plt.plot(times, hp.data.data)
plt.plot(times, hc.data.data)
plt.show()
plt.close()

# scale = 1
phi = IMRPhenomT.IMRPhenomTPhase(times, params, 0.0)
amp = IMRPhenomT.IMRPhenomTAmp(times, params)
hoff = amp * jnp.exp(-1j * phi)
hoff.block_until_ready()

plt.plot(times, jnp.abs(hoff))
plt.plot(times, hoff.real)
plt.plot(times, hoff.imag)
plt.plot(times, abs(hp.data.data**2 + hc.data.data**2)**0.5)
plt.plot(times, hp.data.data)
plt.plot(times, hc.data.data)
plt.show()
plt.close()


plt.plot(times, abs(hp.data.data**2 + hc.data.data**2)**0.5 / abs(hoff))
plt.show()
plt.close()

import IPython; IPython.embed()