"""Synthetic ASVspoof 5-style protocols for tests (no real data)."""
import random
from splitlib.protocol import ALL_CONDITIONS


def eval_protocol(n_roots=100, paired_frac=0.2, c00_token="C00", seed=0, single_with_c00=False):
    rng = random.Random(seed)
    lines, k = [], 0
    for i in range(n_roots):
        spk = f"E_{i % 37:04d}"
        g = "F" if (i % 37) % 2 else "M"
        key = "bonafide" if i % 3 == 0 else "spoof"
        att = "bonafide" if key == "bonafide" else f"A{17 + i % 5}"
        tag = "-" if key == "bonafide" else "AC1"
        root = f"E_{i:010d}"
        if i < int(n_roots * paired_frac):
            for c in ALL_CONDITIONS:
                if c == "C00":
                    codec = c00_token
                    name, seedcol = root, "-"
                else:
                    k += 1
                    codec, name, seedcol = c, f"E_{900000000 + k:010d}", root
                lines.append(f"{spk} {name} {g} {codec} {'-' if c == 'C00' else rng.randint(1, 5)} {seedcol} {tag} {att} {key} -")
        else:
            c = rng.choice(ALL_CONDITIONS[1:] if single_with_c00 else ALL_CONDITIONS)
            if c == "C00" or single_with_c00:
                lines.append(f"{spk} {root} {g} {c00_token} - - {tag} {att} {key} -")
            if c != "C00":
                k += 1
                lines.append(f"{spk} E_{900000000 + k:010d} {g} {c} 1 {root} {tag} {att} {key} -")
    return "\n".join(lines) + "\n"


def dev_protocol(n_speakers=60, utt_per_spk=6, seed=0):
    lines, u = [], 0
    for s in range(n_speakers):
        spk, g = f"D_{s:04d}", ("F" if s % 2 else "M")
        for j in range(utt_per_spk):
            u += 1
            key = "bonafide" if j % 3 == 0 else "spoof"
            att = "bonafide" if key == "bonafide" else f"A{(s + j) % 4 + 1:02d}"
            lines.append(f"{spk} D_{u:010d} {g} - - - {'-' if key == 'bonafide' else 'AC1'} {att} {key} -")
    return "\n".join(lines) + "\n"
