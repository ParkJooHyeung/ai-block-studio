/**
 * 저장 계층. 화면은 ProjectStore 인터페이스만 쓴다.
 * 지금은 LocalProjectStore(기기의 localStorage)이고, 나중에 계정/서버 저장이 생기면
 * 같은 인터페이스로 RemoteProjectStore 를 만들어 setStore() 로 바꾸면 된다.
 */

export interface SavedProject {
  /** 저장 형식 버전 */
  format: 'mlblocks-project';
  version: 1;
  activityId: string;
  /** Blockly 직렬화 JSON */
  workspace: unknown;
  progress: { step: number; completed: number[]; quiz: Record<number, number> };
  updatedAt: string;
}

export interface UploadedFile {
  name: string;
  text: string;
  uploadedAt: string;
}

export interface ProjectStore {
  load(activityId: string): Promise<SavedProject | null>;
  save(project: SavedProject): Promise<void>;
  remove(activityId: string): Promise<void>;
  /** 활동별 마지막 저장 시각 (목록 화면 표시용) */
  listSaved(): Promise<{ activityId: string; updatedAt: string }[]>;
  listFiles(): Promise<UploadedFile[]>;
  saveFile(file: UploadedFile): Promise<void>;
  removeFile(name: string): Promise<void>;
}

const PREFIX = 'mlblocks:v1:';

export class LocalProjectStore implements ProjectStore {
  constructor(private ls: Storage = window.localStorage) {}
  async load(id: string) {
    const raw = this.ls.getItem(`${PREFIX}project:${id}`);
    if (!raw) return null;
    try { return JSON.parse(raw) as SavedProject; } catch { return null; }
  }
  async save(p: SavedProject) {
    this.ls.setItem(`${PREFIX}project:${p.activityId}`, JSON.stringify(p));
  }
  async remove(id: string) { this.ls.removeItem(`${PREFIX}project:${id}`); }
  async listSaved() {
    const out: { activityId: string; updatedAt: string }[] = [];
    for (let i = 0; i < this.ls.length; i++) {
      const k = this.ls.key(i)!;
      if (!k.startsWith(`${PREFIX}project:`)) continue;
      try { const p = JSON.parse(this.ls.getItem(k)!) as SavedProject; out.push({ activityId: p.activityId, updatedAt: p.updatedAt }); } catch { /* 무시 */ }
    }
    return out;
  }
  private files(): UploadedFile[] {
    try { return JSON.parse(this.ls.getItem(`${PREFIX}files`) ?? '[]'); } catch { return []; }
  }
  async listFiles() { return this.files(); }
  async saveFile(f: UploadedFile) {
    const all = this.files().filter((x) => x.name !== f.name).concat([f]);
    this.ls.setItem(`${PREFIX}files`, JSON.stringify(all));
  }
  async removeFile(name: string) {
    this.ls.setItem(`${PREFIX}files`, JSON.stringify(this.files().filter((x) => x.name !== name)));
  }
}

let store: ProjectStore | null = null;
export function getStore(): ProjectStore {
  if (!store) store = new LocalProjectStore();
  return store;
}
export function setStore(s: ProjectStore) { store = s; }

/** 작품 파일 내보내기 (.mlblocks.json) */
export function downloadProject(p: SavedProject) {
  const blob = new Blob([JSON.stringify(p, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${p.activityId}-작품-${p.updatedAt.slice(0, 10)}.mlblocks.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function parseProjectFile(text: string): SavedProject {
  const p = JSON.parse(text);
  if (p?.format !== 'mlblocks-project' || !p.activityId || !p.workspace) throw new Error('이 도구의 작품 파일이 아니에요.');
  return p as SavedProject;
}
