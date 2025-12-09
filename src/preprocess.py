"""
Preprocess the data


"""

import os
from time import time

import librosa
import numpy as np
from scipy.signal import butter, lfilter

from src.config import PreprocessConfig


class Preprocess:
    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg
        self.database_path = cfg.database_path
        self.filename_list: list[str] = self.get_filename_list()

    def get_filename_list(self) -> list[str]:
        """
        wav와 txt 파일 수, 파일명이 동일한지 확인하고 동일하지 않은 경우 예외 처리

        return:
            - sorted wav 파일명 리스트
        """

        # 파일명 리스트 생성
        wav_files = sorted(
            [
                f.replace(".wav", "")
                for f in os.listdir(self.database_path)
                if f.endswith(".wav")
            ]
        )
        txt_files = sorted(
            [
                f.replace(".txt", "")
                for f in os.listdir(self.database_path)
                if f.endswith(".txt")
            ]
        )

        # 파일 수 확인
        if len(wav_files) != len(txt_files):
            raise ValueError(
                f"wav와 txt 파일 수가 동일하지 않습니다: {len(wav_files)} != {len(txt_files)}"
            )

        # 파일명 확인
        for wav_file, txt_file in zip(wav_files, txt_files):
            if wav_file != txt_file:
                raise ValueError(
                    f"wav와 txt 파일명이 동일하지 않습니다: {wav_file}.wav != {txt_file}.txt"
                )
        print("raw data verified")
        return wav_files  # 파일명이 동일하기에 한쪽만 반환

    def process_one_audio_file(self, file_path: str) -> list[np.ndarray]:
        """
        - 오디오 파일을 duration대로 잘라서 sample array 리스트로 반환
        - 마지막 부분 padding된 리스트 반환

        return:
            - segments: list[np.ndarray]
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"file not found: {file_path}")

        # 파일 로드 -> 7초의 샘플 수 계산 -> 오디오를 몇 개로 자를지 계산
        audio, sr = librosa.load(file_path, sr=self.cfg.sample_rate)
        samples_per_segment = int(self.cfg.duration * sr)
        total_segments = int(np.ceil(len(audio) / samples_per_segment))

        # zero padding (duration 배수에 맞게 0으로 패딩)
        padded_audio = np.pad(
            audio,
            (0, samples_per_segment - len(audio)),
            mode="constant",
            constant_values=(0, 0),
        )

        # 오디오 자르기
        segments = []
        for i in range(total_segments):
            start = i * samples_per_segment
            end = start + samples_per_segment
            segment = padded_audio[start:end]
            segments.append(segment)
        return segments

    def butter_pass_filter(self, sample: np.ndarray) -> np.ndarray:
        """
        btype: band or low
        filtering_num: int (0인 경우 패스)
        """
        btype = self.cfg.btype
        nyq = 0.5 * self.cfg.sample_rate
        low = self.cfg.low_cut_freq / nyq
        high = self.cfg.high_cut_freq / nyq

        if btype == "band":
            b, a = butter(self.cfg.n_filtering, [low, high], btype="band")
        elif btype == "low":
            b, a = butter(self.cfg.n_filtering, low, btype="low")
        else:
            raise ValueError(f"Invalid btype: {btype}")

        filtered = lfilter(b, a, sample)
        return filtered


if __name__ == "__main__":
    cfg = PreprocessConfig()
    preprocess = Preprocess(cfg=cfg)

    preprocess.process_one_audio_file(
        file_path=os.path.join(cfg.database_path, "226_1b1_Pl_sc_LittC2SE.wav")
    )
