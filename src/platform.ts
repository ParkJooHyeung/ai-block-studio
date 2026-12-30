/**
 * 실행 환경에 따라 달라지는 부분. 웹사이트는 아래 기본값을 그대로 쓰고,
 * 스마트폰 앱(mobile/)은 시작할 때 setPlatform() 으로 필요한 것만 바꾼다.
 */
export interface Platform {
  /** Blockly.inject 옵션 덮어쓰기 (작은 화면용 배율·확대 버튼 등) */
  editorOptions?: Record<string, unknown>;
  /** 작업대가 준비된 직후 (작은 화면에 맞춘 배치) */
  onEditorReady?(ws: unknown): void;
  /** 파일 저장. 없으면 브라우저 내려받기 */
  saveFile?(name: string, content: string, mime: string): void;
  /** 글자 읽어 주기. 없으면 브라우저 음성 */
  speak?(text: string): void;
  stopSpeak?(): void;
  /** 인쇄 창을 쓸 수 없는 환경 */
  noPrint?: boolean;
}
export const platform: Platform = {};
export function setPlatform(p: Platform) { Object.assign(platform, p); }

/** 글자 파일을 기기에 저장한다 */
export function saveTextFile(name: string, content: string, mime: string) {
  if (platform.saveFile) { platform.saveFile(name, content, mime); return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
