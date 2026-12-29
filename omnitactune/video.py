"""Draws an episode: camera image with the object flow, shear markers of both fingers, reward terms. Used by both tasks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

BLUE, ORANGE, YELLOW, INK, GREY = '#2a78d6', '#eb6834', '#f5d90a', '#0b0b0b', '#8a8984'


def write_gif(path, title, images, now, goal, reference, markers, curves, size, stride=1, fps=10, hold=1.5):
    """images (T, H, H, 3) uint8; everything else in units of the image, from 0 to 1:
    now (T, P, 2) keypoints, goal (T, P, 2) their place in the current sub-goal, reference (L, Q, 2) the flow to follow, drawn as Q lines,
    markers (T, 2, 9, 7, 2) in pixels of the tactile sensor, curves {name: (T,)}, size: width of the zoomed crop.
    The policy runs at 20 Hz: 10 frames per second are half speed with stride 1 and real time with stride 2."""
    n, h = len(images), images.shape[1]
    px = lambda x: x * h - .5
    now, goal, reference = px(now), px(goal), px(reference)
    fig = plt.figure(figsize=(12.4, 4.9), dpi=80, facecolor='white')
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, .95], hspace=.42, wspace=.08, left=.012, right=.985, top=.83, bottom=.115)
    wide, zoom = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
    lo, hi = np.concatenate([reference.reshape(-1, 2), now.reshape(-1, 2)]).min(0), np.concatenate([reference.reshape(-1, 2), now.reshape(-1, 2)]).max(0)
    centre, half = (lo + hi) / 2, (hi - lo).max() / 2 + .05 * h
    centre = np.clip(centre, half, h - half) if half < h / 2 else np.full(2, h / 2)
    half = min(half, h / 2)
    wide.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] + half, centre[1] - half))
    drawn, views = [], []
    for ax in (wide, zoom):
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        views.append(ax.imshow(images[0], interpolation='lanczos'))
    wide.add_collection(LineCollection(list(reference.transpose(1, 0, 2)), colors=YELLOW, linewidths=1.1, alpha=.9))
    trails = LineCollection([], colors=BLUE, linewidths=1.1, alpha=.8)
    wide.add_collection(trails)
    dots = [ax.plot([], [], 'o', color=BLUE, ms=s, mec='white', mew=.4)[0] for ax, s in ((wide, 3), (zoom, 5))]
    rings, = zoom.plot([], [], 'o', mfc='none', mec=ORANGE, ms=6, mew=1.2)
    wide.set_title('flow to follow and path so far', loc='left', fontsize=10, color=INK)
    zoom.set_title('close-up: keypoints and current sub-goal', loc='left', fontsize=10, color=INK)

    pads = grid[0, 2].subgridspec(1, 2, wspace=.08)
    c, r = np.meshgrid(np.arange(7), np.arange(9))
    scale, arrows = max(np.linalg.norm(markers, axis=-1).max() / 1.6, 1e-6), []
    for f, name in enumerate(('left finger', 'right finger')):
        ax = fig.add_subplot(pads[f])
        ax.set(xlim=(-1.2, 7.2), ylim=(9.2, -1.2), xticks=[], yticks=[], aspect='equal')
        ax.spines[:].set_color('#d5d4ce')
        ax.scatter(c, r, s=4, color=GREY)
        arrows.append(ax.quiver(c, r, np.zeros((9, 7)), np.zeros((9, 7)), color=BLUE, angles='xy', scale_units='xy', scale=1, width=.014))
        ax.set_title(name, loc='left', fontsize=10, color=INK)
    time, ax, lines = np.arange(n) / 20, fig.add_subplot(grid[1, 2]), []
    for (name, y), color in zip(curves.items(), (BLUE, ORANGE)):
        ax.plot(time, y, color=color, lw=1, alpha=.25)
        lines.append((ax.plot([], [], color=color, lw=2, label=name)[0], y))
    ax.set(xlim=(0, time[-1]), ylim=(-.02, 1.05), yticks=[0, .5, 1])
    ax.set_xlabel('time [s]', fontsize=9)
    ax.tick_params(labelsize=8, length=0)
    ax.grid(axis='y', color='#e6e5e0', lw=.8)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, .98), ncol=2, frameon=False, fontsize=9)
    fig.legend([Line2D([], [], color=YELLOW, lw=2.5), Line2D([], [], color=BLUE, lw=2, marker='o', ms=5), Line2D([], [], color=ORANGE, lw=0, marker='o', mfc='none', ms=7)],
               ['flow to follow', 'keypoints and their path', 'sub-goal'], loc='upper right', bbox_to_anchor=(.99, .995), ncol=3, frameon=False, fontsize=9)
    head = fig.text(.012, .945, '', fontsize=12, color=INK)

    shown = sorted({*range(0, n, stride), n - 1})
    for t in shown:
        for v in views:
            v.set_data(images[t])
        trails.set_segments(list(now[:t + 1].transpose(1, 0, 2)) if t else [])
        for d in dots:
            d.set_data(*now[t].T)
        rings.set_data(*goal[t].T)
        m = now[t].mean(0)
        zoom.set(xlim=(m[0] - size * h / 2, m[0] + size * h / 2), ylim=(m[1] + size * h / 2, m[1] - size * h / 2))
        for f, q in enumerate(arrows):
            q.set_UVC(markers[t, f, ..., 0] / scale, markers[t, f, ..., 1] / scale)
        for line, y in lines:
            line.set_data(time[:t + 1], y[:t + 1])
        head.set_text(f'{title}   {t / 20:.2f} s' + ('   inserted' if t == n - 1 else ''))
        fig.canvas.draw()
        drawn.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    palette = drawn[len(drawn) // 2].quantize(255, method=Image.Quantize.MEDIANCUT)
    drawn = [d.quantize(palette=palette, dither=Image.Dither.NONE) for d in drawn]
    durations = [int(1000 / fps)] * (len(shown) - 1) + [int(1000 * hold)]
    drawn[0].save(path, save_all=True, append_images=drawn[1:], duration=durations, loop=0, optimize=False)
    print('saved', path)


def choose(success, length, touch, longest=False):
    """The successful episode with the median, or the longest, time in contact."""
    ok = [i for i in range(len(success)) if success[i]]
    assert ok, 'no successful episode, try another --seed'
    ok = sorted(ok, key=lambda i: length[i] - touch[i])
    return ok[-1] if longest else ok[len(ok) // 2]
