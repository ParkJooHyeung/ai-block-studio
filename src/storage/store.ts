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
  /** 'parts' = 학습자가 흩어진 블록을 직접 조립하는 시작 방식으로 저장된 작업 (없으면 예전 완성형 시작) */
  layout?: 'parts';
}

export interface UploadedFile {
  name: string;
  text: string;
  uploadedAt: string;
}

/** 진행 기록 (F12): 완료한 활동, 통과한 도전 카드. 나중에 로그인하면 이 모양 그대로 서버에 올린다 */
export interface ProgressRecord {
  format: 'mlblocks-record';
  version: 1;
  activities: Record<string, { completedAt: string }>;
  /** 키: '활동ID/카드ID' */
  challenges: Record<string, { passedAt: string; values: Record<string, number> }>;
}

export interface Settings { teacherMode: boolean; level?: 'high' | 'middle' | 'elementary' }

export const emptyRecord = (): ProgressRecord => ({ format: 'mlblocks-record', version: 1, activities: {}, challenges: {} });

export interface ProjectStore {
  getRecord(): Promise<ProgressRecord>;
  saveRecord(r: ProgressRecord): Promise<void>;
  getSettings(): Promise<Settings>;
  /** 주어진 칸만 바꾸고 나머지 설정은 그대로 둔다 */
  saveSettings(s: Partial<Settings>): Promise<void>;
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
  async getRecord() {
    try { const r = JSON.parse(this.ls.getItem(`${PREFIX}record`) ?? 'null'); return r?.format === 'mlblocks-record' ? (r as ProgressRecord) : emptyRecord(); } catch { return emptyRecord(); }
  }
  async saveRecord(r: ProgressRecord) { this.ls.setItem(`${PREFIX}record`, JSON.stringify(r)); }
  async getSettings() {
    try { return { teacherMode: false, ...JSON.parse(this.ls.getItem(`${PREFIX}settings`) ?? '{}') } as Settings; } catch { return { teacherMode: false }; }
  }
  async saveSettings(s: Partial<Settings>) { const cur = await this.getSettings(); this.ls.setItem(`${PREFIX}settings`, JSON.stringify({ ...cur, ...s })); }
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
  let p;
  try { p = JSON.parse(text); } catch { throw new Error('작품 파일(.mlblocks.json)이 아니에요. 이 도구에서 [내보내기]로 저장한 파일을 골라 주세요.'); }
  if (p?.format !== 'mlblocks-project' || !p.activityId || !p.workspace) throw new Error('이 도구의 작품 파일이 아니에요.');
  return p as SavedProject;
}
