
import numpy as np
import matplotlib.pyplot as plt

from scipy import signal


# ==========================================
# CONFIGURAÇÕES
# ==========================================

Rb = 1000                  # Taxa de bits (bps)
sps = 32                   # Amostras por bit
Fs = Rb * sps              # Frequência de amostragem
Tb = 1 / Rb

N_BITS = 1000
SPAN = 10                  # Extensão do RRC em símbolos

rolloffs = [0.1, 0.25, 0.5, 0.75, 1.0]
bandwidths = [Rb, 1.5 * Rb]


# ==========================================
# GERAÇÃO DO SINAL
# ==========================================

rng = np.random.default_rng(42)

bits = rng.integers(0, 2, N_BITS)
symbols = 2 * bits - 1     # Polar: 0 -> -1, 1 -> +1

# Inserção de zeros entre os símbolos
upsampled = np.zeros(N_BITS * sps)
upsampled[::sps] = symbols


# ==========================================
# FILTRO RRC
# ==========================================

def rrc_filter(alpha, sps, span):
    t = np.arange(-span * sps // 2,
                   span * sps // 2 + 1) / sps

    h = np.zeros_like(t, dtype=float)

    for i, x in enumerate(t):

        if abs(x) < 1e-10:
            h[i] = 1 + alpha * (4 / np.pi - 1)

        elif alpha > 0 and abs(abs(4 * alpha * x) - 1) < 1e-8:
            h[i] = (
                alpha / np.sqrt(2)
                * (
                    (1 + 2 / np.pi)
                    * np.sin(np.pi / (4 * alpha))
                    +
                    (1 - 2 / np.pi)
                    * np.cos(np.pi / (4 * alpha))
                )
            )

        else:
            h[i] = (
                np.sin(np.pi * (1 - alpha) * x)
                + 4 * alpha * x
                * np.cos(np.pi * (1 + alpha) * x)
            ) / (
                np.pi * x * (1 - (4 * alpha * x)**2)
            )

    # Normalização de energia
    h /= np.sqrt(np.sum(h**2))

    return h


# ==========================================
# CANAL PASSA-BAIXA
# ==========================================

def lowpass_channel(x, B):

    # Butterworth de quarta ordem
    sos = signal.butter(
        4, B,
        btype='lowpass',
        fs=Fs,
        output='sos'
    )

    return signal.sosfilt(sos, x), sos


# ==========================================
# DIAGRAMA DE OLHO
# ==========================================

def eye_diagram(x, delay, title):

    # Instante de amostragem do símbolo
    center = int(round(delay))

    # Retiramos as regiões de transiente
    start = max(center, 2 * sps)
    end = len(x) - 2 * sps

    plt.figure(figsize=(9, 4))

    for i in range(start, end - 2 * sps, sps):

        segment = x[i:i + 2 * sps + 1]

        if len(segment) == 2 * sps + 1:
            t = np.arange(-sps, sps + 1) / sps
            plt.plot(t, segment, color='blue', alpha=0.08)

    plt.axvline(0, color='red', linestyle='--',
                label='Instante de amostragem')

    plt.title(title)
    plt.xlabel('Tempo (períodos de bit)')
    plt.ylabel('Amplitude')
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()


# ==========================================
# SIMULAÇÃO
# ==========================================

for alpha in rolloffs:

    h_rrc = rrc_filter(alpha, sps, SPAN)

    # Transmissor RRC
    tx_rrc = signal.fftconvolve(
        upsampled, h_rrc, mode='full'
    )

    tx_delay = (len(h_rrc) - 1) // 2

    for B in bandwidths:

        # ----------------------------------
        # 1. TRANSMISSÃO COM PULSO RETANGULAR
        # ----------------------------------

        rectangular_tx = np.repeat(symbols, sps)

        channel_rect, sos = lowpass_channel(
            rectangular_tx, B
        )

        # ----------------------------------
        # 2. TRANSMISSÃO COM RRC
        # ----------------------------------

        channel_rrc, sos = lowpass_channel(
            tx_rrc, B
        )

        # Receptor RRC
        received_rrc = signal.fftconvolve(
            channel_rrc, h_rrc, mode='full'
        )

        rx_delay = (len(h_rrc) - 1) // 2

        # Atraso de grupo do canal em DC
        b, a = signal.sos2tf(sos)
        _, gd = signal.group_delay((b, a), w=[0])

        channel_delay = gd[0]

        total_delay = tx_delay + channel_delay + rx_delay

        # ----------------------------------
        # PLOTAGEM
        # ----------------------------------

        eye_diagram(
            channel_rect,
            0,
            f'Retangular | B={B/Rb:.1f} Rb'
        )

        eye_diagram(
            received_rrc,
            total_delay,
            f'RRC | alpha={alpha} | B={B/Rb:.1f} Rb'
        )
