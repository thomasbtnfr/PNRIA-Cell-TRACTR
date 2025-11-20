import tifffile
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_man_track_txt(track_txt_path):
    """
    Charge la table de lignées à partir de man_track.txt.

    Parameters
    ----------
    track_txt_path : str or Path
        Chemin vers le fichier man_track.txt

    Returns
    -------
    dict
        Dictionnaire {label: {'start': B, 'end': E, 'parent': P}}
    """
    tracks = {}
    with open(track_txt_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            L, B, E, P = map(int, line.strip().split())
            tracks[L] = {'start': B, 'end': E, 'parent': P}
    return tracks


def show_frame(sequence_dir, frame_idx):
    """
    Affiche côte à côte l'image originale et la segmentation (man_track).

    Parameters
    ----------
    sequence_dir : str or Path
        Dossier contenant tT.tif et man_trackT.tif
    frame_idx : int
        Index temporel du frame à afficher (0-based)
    """
    sequence_dir = Path(sequence_dir)

    # Chargement des TIFF multipages
    tT_path = next(sequence_dir.glob("t*.tif"))
    man_track_path = next(sequence_dir.glob("man_track*.tif"))

    raw_stack = tifffile.imread(tT_path)
    man_stack = tifffile.imread(man_track_path)

    # Sélection de la frame
    raw_img = raw_stack[frame_idx]
    man_img = man_stack[frame_idx]

    # Palette de couleurs pour les labels uniques
    unique_labels = np.unique(man_img)
    unique_labels = unique_labels[unique_labels > 0]
    n_colors = len(unique_labels)
    colors = np.random.randint(0, 255, (n_colors + 1, 3), dtype=np.uint8)

    # Conversion man_track en RGB
    seg_color = np.zeros((*man_img.shape, 3), dtype=np.uint8)
    for i, lbl in enumerate(unique_labels):
        seg_color[man_img == lbl] = colors[i]

    # Affichage
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(raw_img, cmap="gray")
    axes[0].set_title(f"Original Frame {frame_idx}")
    axes[0].axis("off")

    axes[1].imshow(seg_color)
    axes[1].set_title(f"Tracking Ground Truth (man_track{frame_idx:03d}.tif)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()



from pathlib import Path

dataset = 'moma'

ctc_train = Path(f'/home/hcourtei/Projects/Cell_proj/local_dev/data/{dataset}/CTC/train')
ctc_val   = Path(f'/home/hcourtei/Projects/Cell_proj/local_dev/data/{dataset}/CTC/val')

# Lister les dossiers de vidéos (noms numériques)
train_videos = sorted([x.name for x in ctc_train.iterdir() if x.is_dir() and x.name.isdigit()])
val_videos   = sorted([x.name for x in ctc_val.iterdir() if x.is_dir() and x.name.isdigit()])

print(f"Train ({len(train_videos)} vidéos) : {train_videos}")
print(f"Val   ({len(val_videos)} vidéos) : {val_videos}")
