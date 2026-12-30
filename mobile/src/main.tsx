import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from '../../src/App';
import '../../src/styles.css';
import './mobile.css';
import { restoreBackup, setupNative } from './native';
import { setupEditor } from './editor';
import { PhoneShell } from './PhoneShell';

async function start() {
  document.documentElement.dataset.app = 'phone';
  await restoreBackup(); // 저장소가 비워졌으면 백업에서 되살린 뒤 화면을 그린다
  setupEditor();
  setupNative();
  createRoot(document.getElementById('root')!).render(<StrictMode><App /><PhoneShell /></StrictMode>);
}
void start();
