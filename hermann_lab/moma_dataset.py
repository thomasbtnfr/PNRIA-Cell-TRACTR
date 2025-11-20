import re
import numpy as np
from PIL import Image
from pathlib import Path

# ==============================================================
# 1️⃣  CONFIG – MODIFIEZ‑LES UNE SEULE FOIS SI NÉCESSAIRE
# ==============================================================

ROOT_DIR = "/home/hcourtei/Projects/Cell_proj/local_dev/data/moma/COCO"
SPLIT    = "train"          # ou "val"

IMG_DIR  = Path(ROOT_DIR) / SPLIT / "img"
GT_DIR   = Path(ROOT_DIR) / SPLIT / "gt"
MAN_DIR  = Path(ROOT_DIR) / "man_track" / SPLIT   # <— même niveau que train/val


class VideoFrames:
    """
    Initialise avec l’identifiant d’une vidéo (ex. "02").

    * ``len(vf)``                → nombre de frames disponibles.
    * ``vf[i]``                  → (image_path, gt_path, man_track_path) de la i‑ème frame.
    * ``for img,gt,man in vf:``  → itération paresseuse sur toutes les frames.
    """

    # expression qui reconnait le nom d’une frame et extrait l’id vidéo
    _FRAME_RE = re.compile(r"CTC_(\d{2,})_frame_(\d{3})\.tif$", re.IGNORECASE)

    def __init__(self, video_id):
        self.video_id = f'{video_id:02d}'

        # ---------------------------------------------------------
        # 1️⃣  Recherche des couples (image, gt)
        # ---------------------------------------------------------
        self._frames = []                         # [(Path_img, Path_gt), …]

        for img_path in sorted(IMG_DIR.iterdir()):
            if not img_path.is_file():
                continue
            m = self._FRAME_RE.match(img_path.name)
            if not m or m.group(1) != self.video_id:
                continue                         # ce n’est pas une frame de la vidéo demandée

            # masque : d’abord dans gt/, sinon on regarde dans le même sous‑dossier
            # du répertoire man_track (certaines installations le placent là).
            gt_path = GT_DIR / img_path.name
            if not gt_path.is_file():
                gt_path = MAN_DIR / self.video_id / img_path.name
            if gt_path.is_file():
                self._frames.append((img_path, gt_path))

        if not self._frames:
            raise FileNotFoundError(f"Aucun couple image/gt trouvé pour la vidéo {self.video_id!r}")

        # ---------------------------------------------------------
        # 2️⃣  Chemin du fichier man_track (identique pour toutes les frames)
        # ---------------------------------------------------------
        # votre arborescence :  COCO/man_track/<split>/<id>.txt  (ou .tif)
        self.man_track = MAN_DIR / f"{self.video_id}.txt"


    def __len__(self):
        """Nombre de frames disponibles pour cette vidéo."""
        return len(self._frames)

    def __getitem__(self, idx):
        """Renvoie (image_path, gt_path, man_track_path) pour la frame idx."""
        if idx < 0:
            idx = len(self) + idx          # prise en charge des indices négatifs
        if idx < 0 or idx >= len(self):
            raise IndexError("frame index out of range")
        img_path, gt_path = self._frames[idx]
        return img_path, gt_path,

    def __iter__(self):
        """Itération paresseuse sur toutes les frames."""
        for img_path, gt_path in self._frames:
            yield img_path, gt_path


# ==============================================================
# 3️⃣  Petit script d’exemple (exécutez ce fichier directement)
# ==============================================================

if __name__ == "__main__":
    # changez l’identifiant selon la vidéo que vous voulez inspecter
    vf = VideoFrames(2)

    print(f"\n=== Vidéo {vf.video_id} ===")
    print(f"Nombre de frames  : {len(vf)}")
    print(f"man_track (texte) : {vf.man_track}\n")

    # afficher les trois premières frames uniquement
    for i, (img, gt) in enumerate(vf):
        print(f"frame {i:02d}")
        print(f"   image : {img}")
        print(f"   GT    : {gt}")
        if i == 2:                 # on s’arrête après 3 frames pour l’exemple
            break
    img_path, gt_path = vf[0]
    img = np.array(Image.open(str(img_path)))
    gt =  np.array(Image.open(str(gt_path)))
    print(gt_path)
    print(np.unique(gt))
    print(vf.man_track.read_text())


