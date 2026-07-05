# Neural

A standalone C++/JUCE sound toy where a 2048-cell recurrent neural field generates the music directly. Over time the network loses neurons, erodes synapses, and forcibly rewires around dead cells. The result starts as a coherent shifting drone/pattern instrument and gradually becomes fragmented, sparse, noisy, and unstable.

## Controls

- **Decay**: speed of neuron loss and synaptic erosion.
- **Reconfiguration**: how aggressively the remaining network rewires and compensates.
- **Stimulation**: external drive into the neural field.
- **Tone**: brightness and harmonic intensity.
- **Level**: output volume.
- **Reset**: rebuild the neural field with a new seed.
- **Lesion**: instantly remove a cluster of neurons.
- **Hold loss**: freeze further neuron death while the current damaged network keeps playing.

## Build

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

The built app is created at `build/Neural_artefacts/Neural.app`.

The CMake project will use `NEURAL_JUCE_DIR`, then `JUCE_PATH`, then the local JUCE checkout at `/Users/user/Documents/Granny/JUCE`. If none of those exist, it fetches JUCE 8.0.8.
