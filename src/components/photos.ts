/** 웹캠 사진은 메모리에만 둔다 (기기 밖으로 나가지 않고, 새로고침하면 사라진다) */
import type { ImageInput } from '../engine/types';

const photos = new Map<string, ImageInput[]>();
const thumbs = new Map<string, string[]>();
const listeners = new Set<() => void>();

export const photoStore = {
  get: (name: string) => photos.get(name) ?? [],
  thumbs: (name: string) => thumbs.get(name) ?? [],
  add(name: string, img: ImageInput, thumb: string) {
    photos.set(name, [...this.get(name), img]);
    thumbs.set(name, [...this.thumbs(name), thumb].slice(-60));
    listeners.forEach((l) => l());
  },
  clear(name: string) { photos.delete(name); thumbs.delete(name); listeners.forEach((l) => l()); },
  subscribe(fn: () => void) { listeners.add(fn); return () => { listeners.delete(fn); }; },
};
