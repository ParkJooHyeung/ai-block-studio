import { useState } from 'react';

type Facing = 'environment' | 'user';
let facing: Facing = 'environment';

/** 휴대폰은 카메라가 앞뒤로 있다. 활동 화면이 카메라를 켤 때 고른 쪽을 쓰게 한다 */
const media = navigator.mediaDevices;
if (media?.getUserMedia) {
  const orig = media.getUserMedia.bind(media);
  media.getUserMedia = (c) => orig(c?.video ? { ...c, video: { ...(typeof c.video === 'object' ? c.video : {}), facingMode: facing } } : c);
}

export function CameraSwitch() {
  const [f, setF] = useState<Facing>(facing);
  async function flip() {
    const prev = facing;
    facing = f === 'user' ? 'environment' : 'user';
    const video = document.querySelector<HTMLVideoElement>('.cam-box video');
    const old = video?.srcObject as MediaStream | null;
    if (video && old) {
      old.getTracks().forEach((t) => t.stop()); // 휴대폰은 두 카메라를 동시에 켜지 못한다
      try {
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false });
      } catch {
        facing = prev;
        video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 320, height: 240 }, audio: false }).catch(() => null);
      }
      await video.play().catch(() => {});
    }
    setF(facing);
  }
  return <button className="ph-cam btn" onClick={() => void flip()}>🔄 {f === 'user' ? '앞' : '뒤'} 카메라</button>;
}
