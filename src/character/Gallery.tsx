import { EMPTY_SHAPE, GROWTH_NAMES, Robot, STATE_NAMES, type CharState } from './Robot';
import { ITEMS } from './prefs';

/** #character : 캐릭터 표정·모양 모아 보기 (교사·검토용) */
export function CharacterGallery() {
  const states = Object.keys(STATE_NAMES) as CharState[];
  const shapes = [
    { name: '신경망 3층 (ReLU 8·8, 시그모이드 4)', s: { ...EMPTY_SHAPE, growth: 2 as const, rings: [{ units: 8, act: 'relu' }, { units: 8, act: 'relu' }, { units: 4, act: 'sigmoid' }] } },
    { name: '드롭아웃 + 정규화', s: { ...EMPTY_SHAPE, growth: 2 as const, dropout: true, normalize: true, rings: [{ units: 8, act: 'relu' }, { units: 8, act: 'relu' }] } },
    { name: 'KNN K=5', s: { ...EMPTY_SHAPE, growth: 2 as const, friends: 5 } },
    { name: '트리 깊이 3 + 데이터 150', s: { ...EMPTY_SHAPE, growth: 2 as const, cards: 3, data: 150 } },
    { name: 'CNN 필터 6', s: { ...EMPTY_SHAPE, growth: 3 as const, lenses: 6 } },
    { name: '치우친 데이터', s: { ...EMPTY_SHAPE, growth: 2 as const, biased: true } },
    { name: '학습 중 60%', s: { ...EMPTY_SHAPE, growth: 2 as const, progress: 0.6, rings: [{ units: 4, act: 'relu' }] } },
  ];
  return (
    <div className="home notices">
      <a href="#" className="back">← 처음으로</a>
      <h1>블록이 모아 보기</h1>
      <p className="muted">이 도구만의 로봇 학생 캐릭터예요. 표정 8가지, 자라는 4단계, 모델 설정에 따른 모양, 꾸미기 소품이에요.</p>
      <h2>표정</h2>
      <div className="gal">{states.map((st) => <figure key={st}><Robot state={st} shape={{ ...EMPTY_SHAPE, growth: 2 }} size={110} /><figcaption>{st} · {STATE_NAMES[st]}</figcaption></figure>)}</div>
      <h2>자라는 단계</h2>
      <div className="gal">{[0, 1, 2, 3].map((g) => <figure key={g}><Robot state="idle" shape={{ ...EMPTY_SHAPE, growth: g as 0 | 1 | 2 | 3 }} size={110} /><figcaption>{GROWTH_NAMES[g]}</figcaption></figure>)}</div>
      <h2>모델 설정에 따른 모양</h2>
      <div className="gal">{shapes.map((x) => <figure key={x.name}><Robot state="idle" shape={x.s} size={130} /><figcaption>{x.name}</figcaption></figure>)}</div>
      <h2>꾸미기 소품</h2>
      <div className="gal">{ITEMS.map((i) => <figure key={i.id}><Robot state="joy" shape={{ ...EMPTY_SHAPE, growth: 2, item: i.id }} size={100} /><figcaption>{i.name}</figcaption></figure>)}</div>
    </div>
  );
}
