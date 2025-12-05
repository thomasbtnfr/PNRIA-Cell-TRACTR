from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.animation as animation
from moma_dataset import VideoFrames


def assign_colors(gt):
    """Crée une image RGB pseudo-colorée à partir du GT."""
    ids = np.unique(gt)
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(ids.max() + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]
    return colors[gt]


def parse_man_track(path):
    """
    Parse le fichier man_track.txt et renvoie un dict label -> (B, E, P)
    """
    track_dict = {}
    for line in path.read_text().strip().splitlines():
        L, B, E, P = map(int, line.split())
        track_dict[L] = (B, E, P)
    return track_dict


def find_divisions(track_dict):
    """Retourne une liste [(parent, [enfants...], frame_division)]."""
    parent_to_children = {}
    for child, (B, E, P) in track_dict.items():
        if P != 0:
            parent_to_children.setdefault(P, []).append((child, B))
    divisions = []
    for parent, children in parent_to_children.items():
        if len(children) >= 2:
            # la frame de division = première frame d'apparition des enfants
            frame_div = min(b for _, b in children)
            divisions.append((parent, [c for c, _ in children], frame_div))
    return divisions

def build_discrete_colormap(labels):
    """
    Crée une colormap discrète basée sur un ensemble de labels entiers.
    Chaque ID a une couleur unique, stable et bien distincte.
    """
    np.random.seed(42)
    n = max(labels) + 1
    colors = np.zeros((n, 3))
    colors[0] = [0, 0, 0]  # fond noir
    colors[labels] = np.random.rand(len(labels), 3)
    return ListedColormap(colors)


def view_video(vf, fps=10, file_gif=None):
    """Affiche une frame + GT superposée, navigation ← → et divisions rouges."""
    tracks = parse_man_track(vf.man_track)
    divisions = find_divisions(tracks)
    all_labels = np.array(list(tracks.keys()))
    cmap = build_discrete_colormap(all_labels)
    print(f"[INFO] {len(divisions)} divisions détectées.")
    for p, c, f in divisions:
        print(f"  - parent {p} → enfants {c} à frame {f}")
    frame_idx = 0
    fig, ax = plt.subplots(figsize=(6, 6))
    plt.axis("off")
    def compute_centroids(gt):
        centroids = {}
        for lbl in np.unique(gt):
            if lbl == 0:
                continue
            y, x = np.where(gt == lbl)
            centroids[int(lbl)] = (int(x.mean()), int(y.mean()))
        return centroids
    def update(idx):
        ax.clear()
        img_path, gt_path = vf[idx]
        img = np.array(Image.open(img_path))
        gt = np.array(Image.open(gt_path))
        ax.imshow(img, cmap="gray")
        ax.imshow(gt, cmap=cmap, alpha=0.5, vmin=0, vmax=cmap.N)
        ax.set_title(f"Vidéo {vf.video_id} – Frame {idx:03d}")
        ax.axis("off")
        centroids = compute_centroids(gt)
        # IDs des cellules visibles
        labels = np.unique(gt)
        labels = labels[labels != 0]
        for lbl in labels:
            if lbl not in tracks:
                continue
            cx, cy = centroids[lbl]
            ax.text(cx, cy, str(lbl), color="white", ha="center", va="center",
                    fontsize=8, weight="bold")
        # Divisions à cette frame (tolérance ±5 frames)
        for parent, children, frame_div in divisions:
            if idx  == frame_div:
                child1, child2 = children
                if child1 in labels and child2 in labels:
                        cx, cy = centroids[child1]
                        px, py = centroids[child2]
                        ax.plot([px, cx], [py, cy], color="red", linewidth=4)  # Afficher le trait rouge
        plt.show()

    if file_gif:
        anim = animation.FuncAnimation(fig, update, frames=len(vf), interval=1000 / fps, blit=False)
        anim.save(file_gif, fps=fps)
        plt.show()
    else:
        fig.canvas.draw_idle()
        def on_key(event):
            nonlocal frame_idx
            if event.key == "right":
                frame_idx = min(frame_idx + 1, len(vf) - 1)
                update(frame_idx)
            elif event.key == "left":
                frame_idx = max(frame_idx - 1, 0)
                update(frame_idx)
        fig.canvas.mpl_connect("key_press_event", on_key)
        update(frame_idx)




if __name__ == "__main__":
    root_dir = "/home/hcourtei/Projects/Cell_proj/data_temp/moma_asym/COCO"
    vf = VideoFrames(1, root_dir)
    view_video(vf, file_gif=None, fps=10 )