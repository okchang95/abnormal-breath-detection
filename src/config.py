from dataclasses import dataclass


@dataclass
class PreprocessConfig:
    database_path: str = "./data/raw/ICBHI_final_database/"

    # mel spectrogram
    sample_rate: int = 8000  # sample rate
    n_mels: int = 64  # number of mel bins
    n_fft: int = 512  # number of FFT bins
    hop_length: int = n_fft // 2  # hop length
    fmax: int = 2000  # maximum frequency

    # segmentation
    duration: int = 7  # segment duration

    # noise filtering
    btype: str = "band"  # band or low
    n_filtering: int = 0  # number of filtering
    low_cut_freq: int = 50  # low cut frequency
    high_cut_freq: int = 2000  # high cut frequency
    order: int = 5  # order of filtering (높을수록 급격하게 소리가 깎임)

    # image size
    size: tuple[int, int] = (224, 224)  # image size

    # frequency range
    # wheeze: 300-1500 Hz
    # crackle: 50-1500 Hz
    # normal: 50-1500 Hz
    wheeze_fmin: int = 300  # minimum frequency for wheeze
    wheeze_fmax: int = 1500  # maximum frequency for wheeze
    crackle_fmin: int = 300  # minimum frequency for crackle
    crackle_fmax: int = 1500  # maximum frequency for crackle
    normal_fmin: int = 50  # minimum frequency for normal
    normal_fmax: int = 1500  # maximum frequency for normal

    @classmethod
    def exp0(cls):
        """
        baseline
        -
        """
        return cls()

    @classmethod
    def exp1(cls):
        return cls()
