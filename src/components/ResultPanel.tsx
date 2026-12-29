import { HillView } from './middle';
import { DrawPanel } from './DrawPanel';
import { getLevel } from '../level';
import { CardSort, CardsView, LineGame, NoiseView, type CardSortDef } from './elementary';
import { SoundPanel } from './SoundPanel';
import { useEffect, useState } from 'react';
import type { ResultState } from '../runner/runner';
import type { UploadedFile } from '../storage/store';
import { Boundary, Confusion, Contour, KHistory, LossCurve, Network, Scatter } from './charts';
import { WebcamPanel } from './WebcamPanel';
import { ClusterView, SigmoidView, StatsView, TreeView, TruthView } from './charts2';
import { ArithView, CompareView, FillView, GenImagesView, LatentGridView, LatentScatter, ParamsView, PatchesView, PrefCards, ProbeView, ReconView, RewardView, RouterView, SizesView, StyleView, VitAttnView } from './charts4';
import { RLStageView } from './charts7';
import { HorizonErrorView, SeriesView, WeightsView } from './charts9';
import { AgreementView, AlCurveView, AlQueriesView, CoverageView, DataCardView, IssuesView, ItemMapView, LabelCompareView, NeighborsView, ProfileView, RatingsView, RecListView, RecScoresView } from './charts10';
import { CvView, DemoLauncher, DrawPad, FilterView, PlanCardView, PRFView, RecordsView, RegressionView, ReportView } from './charts8';
import { AdversarialView, ClientsView, GroupCountsView, GroupScoresView, ImportanceView, SaliencyView } from './charts6';
import { HfLoadView, LlmTextView, NextTokensView, TranscriptsView, CaptionsView, CostView, MelView, MicRecorder, QueriesView, RagEvalView, RagView, RetrievedView, SegScoreView, SegView, SpacetimeView, VideoView } from './charts5';
import { AttentionMap, DiffusionView, EmbeddingMap, HeadsView, PairsPreview, SamplesView, ScalingView, TimingView, TokensView, WordCounts, WordResults } from './charts4';
import { BoxesView, ByDistanceView, DetectStats, FeatureMapsView, FiltersView, GeneratedView, GradNormsView, HiddenView, LayerTable, MistakesView, PixelGallery, SequencePreview } from './charts3';

export type Tab = 'data' | 'chart' | 'webcam' | 'draw' | 'sound' | 'line' | 'sort' | 'code';

interface Props {
  result: ResultState;
  tab: Tab;
  onTab(t: Tab): void;
  tabs: Tab[];
  webcamClasses: string[];
  drawClasses?: string[];
  soundClasses?: string[];
  cardSort?: CardSortDef;
  code?: string;
  files: UploadedFile[];
  onUpload(f: File): void;
  onRemoveFile(name: string): void;
}

const TAB_NAMES: Record<Tab, string> = { data: '데이터', chart: '그래프', webcam: '웹캠', draw: '그리기', sound: '소리', line: '선 긋기 놀이', sort: '카드 나누기', code: '코드' };

export function ResultPanel(p: Props) {
  const r = p.result;
  return (
    <aside className="results" aria-label="결과 패널">
      <div className="tabs" role="tablist">
        {p.tabs.map((t) => (
          <button key={t} role="tab" aria-selected={p.tab === t} className={p.tab === t ? 'on' : ''} onClick={() => p.onTab(t)}>{TAB_NAMES[t]}</button>
        ))}
      </div>
      {r.messages.length > 0 && <div className="say">{r.messages.map((m, i) => <div className="bubble" key={i}>{m}</div>)}</div>}
      {r.demo && <DemoLauncher d={r.demo} />}
      <div className="tab-body">
        {p.tab === 'data' && <DataTab {...p} />}
        {p.tab === 'chart' && <ChartTab r={r} code={p.code} />}
        {p.tab === 'sound' && <SoundPanel classes={p.soundClasses ?? []} />}
        {p.tab === 'line' && <LineGame ai={r.scatter?.line} />}
        {p.tab === 'sort' && p.cardSort && <CardSort def={p.cardSort} />}
        {p.tab === 'draw' && <DrawPanel classes={p.drawClasses ?? []} live={r.liveDraw ? r.live : undefined} />}
        {p.tab === 'webcam' && <WebcamPanel classes={p.webcamClasses} live={r.live} detect={r.liveDetect} />}
        {p.tab === 'code' && <pre className="code">{p.code ?? ''}</pre>}
      </div>
    </aside>
  );
}

function ChartTab({ r, code }: { r: ResultState; code?: string }) {
  const empty = !r.scatter && !r.boundary && !r.contour && !r.hill && !(r.showLoss || r.history.length) && !r.network && !r.accuracy && !r.confusion && !r.kHistory.length
    && !r.tree && !r.truth && !r.clusters && !r.sigmoid && !r.stats
    && !r.featureMaps && !r.filters && !r.mistakes && !r.gradRuns?.length && !r.boxes && !r.detectStats && !r.hidden && !r.byDistance?.length && !r.generated?.length && !r.layerTable
    && !r.embedding && !r.wordResults?.length && !r.attention && !r.translations?.length && !r.heads && !r.tokens && !r.scaling && !r.samples && !r.diffusion && !r.timing
    && !r.patches && !r.vitAttn && !r.fills && !r.recon && !r.latent && !r.latentGrid && !r.genImages && !r.params && !r.style && !r.prefs && !r.compare && !r.router && !r.arith && !r.sizes && !r.probe && !r.rlRewards
    && !r.seg && !r.segScore && !r.captions && !r.retrieved && !r.video && !r.spacetime && !r.rag && !r.ragEval && !r.cost?.length && !r.queries && !r.mel?.length && !r.hfLoad && !r.llmText && !r.nextTokens && !r.transcripts?.length
    && !r.groupCounts && !r.groupScores && !r.adversarial && !r.importance && !r.saliency && !r.clients && !r.rl
    && !r.plan && !r.metricsPRF && !r.regression && !r.cv && !r.records && !r.report && !r.demo && !r.filter && !r.drawPad && !r.series?.length && !r.tsWeights && !r.horizonError
    && !r.ratingsView && !r.recScores && !r.neighbors && !r.recList && !r.profile && !r.itemMap && !r.recCoverage && !r.labelCompare && !r.agreement && !r.issues && !r.alCurves && !r.dataCard && !r.cards && !r.noisePic;
  if (empty) return <p className="muted">▶ 실행을 누르면 결과가 여기에 그려져요.</p>;
  return (
    <div className="charts">
      {r.plan && <PlanCardView p={r.plan} />}
      {r.accuracy && (
        <div className="tile">
          <span className="muted">{r.accuracy.on} 데이터{r.accuracy.count ? ` ${r.accuracy.count}개` : ''}</span>
          {r.accuracy.value !== undefined && getLevel() === 'elementary' && r.accuracy.count ? <b>{r.accuracy.count}개 중 {Math.round(r.accuracy.value * r.accuracy.count)}개 맞혔어요</b>
            : r.accuracy.value !== undefined ? <b>정확도 {(r.accuracy.value * 100).toFixed(1)}%</b> : r.accuracy.mse !== undefined ? <b>평균제곱오차 {r.accuracy.mse.toFixed(2)}</b> : <b>-</b>}
        </div>
      )}
      {r.noisePic && <NoiseView n={r.noisePic} />}
      {r.cards && <CardsView c={r.cards} />}
      {r.stats && <StatsView list={r.stats} />}
      {r.groupScores && <GroupScoresView g={r.groupScores} />}
      {r.groupCounts && <GroupCountsView g={r.groupCounts} />}
      {r.adversarial && <AdversarialView key={`${r.adversarial.items?.length ?? 0}-${r.adversarial.chosen}`} a={r.adversarial} />}
      {r.saliency && <SaliencyView s={r.saliency} />}
      {r.importance && <ImportanceView m={r.importance} />}
      {r.clients && <ClientsView c={r.clients} />}
      {r.rl && <RLStageView v={r.rl} />}
      {r.series?.map((d) => <SeriesView key={d.title} d={d} />)}
      {r.tsWeights && <WeightsView w={r.tsWeights} />}
      {r.horizonError && <HorizonErrorView e={r.horizonError} />}
      {r.dataCard && <DataCardView d={r.dataCard} />}
      {r.ratingsView && <RatingsView v={r.ratingsView} />}
      {r.recScores && <RecScoresView s={r.recScores} />}
      {r.neighbors && <NeighborsView n={r.neighbors} />}
      {r.profile && <ProfileView p={r.profile} />}
      {r.recList && <RecListView key={`${r.recList.user}-${r.recList.lambda}-${r.recList.model}`} r={r.recList} />}
      {r.itemMap && <ItemMapView m={r.itemMap} />}
      {r.recCoverage && <CoverageView c={r.recCoverage} />}
      {r.labelCompare && <LabelCompareView l={r.labelCompare} />}
      {r.agreement && <AgreementView g={r.agreement} />}
      {r.issues && <IssuesView i={r.issues} />}
      {r.alCurves && (r.showAlCurve || !r.showAlQueries) && <AlCurveView c={r.alCurves} />}
      {r.alQueries && r.showAlQueries && <AlQueriesView q={r.alQueries} />}
      {r.drawPad && <DrawPad />}
      {r.filter && <FilterView f={r.filter} />}
      {r.metricsPRF && <PRFView m={r.metricsPRF} />}
      {r.regression && <RegressionView r={r.regression} />}
      {r.cv && <CvView c={r.cv} />}
      {r.showRecords && r.records && <RecordsView rows={r.records} />}
      {r.report && <ReportView r={r} code={code} />}
      {r.hfLoad && <HfLoadView l={r.hfLoad} />}
      {r.nextTokens && <NextTokensView n={r.nextTokens} />}
      {r.llmText && <LlmTextView l={r.llmText} />}
      {r.transcripts && r.transcripts.length > 0 && <TranscriptsView list={r.transcripts} />}
      {r.segScore && <SegScoreView s={r.segScore} />}
      {r.seg && <SegView s={r.seg} />}
      {r.retrieved && <RetrievedView r={r.retrieved} />}
      {r.captions && <CaptionsView c={r.captions} examples={r.captionExamples} />}
      {r.spacetime && <SpacetimeView s={r.spacetime} />}
      {r.video && <VideoView key={r.video.title} v={r.video} />}
      {r.ragEval && <RagEvalView r={r.ragEval} />}
      {r.rag && <RagView r={r.rag} />}
      {r.cost && r.cost.length > 0 && <CostView list={r.cost} />}
      {r.queries && <QueriesView q={r.queries} />}
      {r.mel && r.mel.length > 0 && <MelView list={r.mel} />}
      {r.prefs && <PrefCards key={r.prefs.pairs.map((q) => q.a).join('|') + r.prefs.pending} p={r.prefs} />}
      {r.probe && <ProbeView p={r.probe} />}
      {r.params && <ParamsView p={r.params} />}
      {r.compare && <CompareView c={r.compare} />}
      {r.style && r.style.length > 0 && <StyleView list={r.style} />}
      {r.arith && <ArithView a={r.arith} />}
      {r.rlRewards && r.rlRewards.length > 0 && <RewardView list={r.rlRewards} />}
      {r.sizes && r.sizes.length > 0 && <SizesView list={r.sizes} />}
      {r.genImages && <GenImagesView g={r.genImages} />}
      {r.recon && <ReconView r={r.recon} />}
      {r.latent && <LatentScatter l={r.latent} />}
      {r.latentGrid && <LatentGridView g={r.latentGrid} />}
      {r.fills && r.fills.length > 0 && <FillView list={r.fills} />}
      {r.vitAttn && <VitAttnView v={r.vitAttn} />}
      {r.patches && <PatchesView p={r.patches} />}
      {r.router && <RouterView r={r.router} />}
      {r.timing && <TimingView t={r.timing} />}
      {r.scaling && <ScalingView s={r.scaling} />}
      {r.tokens && <TokensView t={r.tokens} />}
      {(r.attention || (r.translations && r.translations.length > 0)) && <AttentionMap a={r.attention} translations={r.translations} />}
      {r.heads && <HeadsView h={r.heads} />}
      {r.wordResults && r.wordResults.length > 0 && <WordResults list={r.wordResults} />}
      {r.embedding && <EmbeddingMap e={r.embedding} />}
      {r.diffusion && <DiffusionView key={`${r.diffusion.T}-${r.diffusion.trajectory?.length ?? 0}`} d={r.diffusion} />}
      {r.samples && !r.diffusion && <SamplesView s={r.samples} />}
      {r.generated && r.generated.length > 0 && <GeneratedView list={r.generated} />}
      {r.boxes && <BoxesView b={r.boxes} stats={r.detectStats} />}
      {!r.boxes && r.detectStats && <DetectStats s={r.detectStats} />}
      {r.byDistance && r.byDistance.length > 0 && <ByDistanceView runs={r.byDistance} />}
      {r.hidden && <HiddenView h={r.hidden} />}
      {r.gradRuns && r.gradRuns.length > 0 && <GradNormsView runs={r.gradRuns} />}
      {r.featureMaps && <FeatureMapsView f={r.featureMaps} />}
      {r.filters && <FiltersView filters={r.filters} />}
      {r.mistakes && <MistakesView m={r.mistakes} />}
      {r.truth && <TruthView t={r.truth} />}
      {r.clusters && <ClusterView c={r.clusters} kInertia={r.kInertia} />}
      {r.hill && <HillView h={r.hill} />}
      {r.contour && <Contour c={r.contour} />}
      {r.boundary && <Boundary s={r.boundary} />}
      {!r.boundary && r.scatter && <Scatter s={r.scatter} />}
      {r.sigmoid && <SigmoidView s={r.sigmoid} />}
      {r.tree && <TreeView t={r.tree} />}
      {(r.showLoss || (r.history.length > 1 && !r.contour && !r.hill && !r.clusters)) && <LossCurve history={r.history} title={r.clusters ? '군집 거리합' : undefined} />}
      {r.network && <Network n={r.network} />}
      {r.confusion && <Confusion c={r.confusion} />}
      {r.layerTable && <LayerTable t={r.layerTable} />}
      <KHistory rows={r.kHistory} />
    </div>
  );
}

function DataTab(p: Props) {
  const d = p.result.dataset;
  const [drag, setDrag] = useState(false);
  return (
    <div>
      <div className={`drop ${drag ? 'over' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) p.onUpload(f); }}>
        <label className="btn">
          CSV 올리기
          <input type="file" accept=".csv,text/csv" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) p.onUpload(f); e.target.value = ''; }} />
        </label>
        <span className="muted small">또는 파일을 여기로 끌어다 놓기. 파일은 이 기기에만 저장돼요.</span>
      </div>
      {p.files.length > 0 && (
        <ul className="files">{p.files.map((f) => <li key={f.name}><code>{f.name}</code> <button className="link" onClick={() => p.onRemoveFile(f.name)}>지우기</button></li>)}</ul>
      )}
      {p.result.micClasses && p.result.micClasses.length > 0 && <MicRecorder classes={p.result.micClasses} />}
      {p.result.pixels ? <PixelGallery p={p.result.pixels} /> : p.result.pairsPreview ? <PairsPreview p={p.result.pairsPreview} /> : p.result.wordCounts ? <WordCounts list={p.result.wordCounts} /> : p.result.sequence ? <SequencePreview ds={p.result.sequence.ds} /> : d ? <DataTable d={d} /> : <p className="muted">데이터 블록을 실행하면 표가 보여요.</p>}
    </div>
  );
}

function DataTable({ d }: { d: NonNullable<ResultState['dataset']> }) {
  const [limit, setLimit] = useState(30);
  useEffect(() => setLimit(30), [d]);
  const label = (y: number) => (d.task === 'classification' ? d.classNames?.[y] ?? y : +y.toFixed(2));
  return (
    <div>
      <p className="small"><b>{d.name}</b> · {d.rows.length}줄 · 특징 {d.features.length}개({d.features.join(', ')}) · 정답 <b>{d.label}</b>{d.classNames ? ` (${d.classNames.join(', ')})` : ''}</p>
      <div className="table-wrap">
        <table className="data">
          <thead><tr><th>#</th>{d.features.map((f) => <th key={f} className="feat">{f}</th>)}<th className="lab">{d.label}</th></tr></thead>
          <tbody>{d.rows.slice(0, limit).map((row, i) => (
            <tr key={i}><td className="muted">{i + 1}</td>{row.x.map((v, j) => <td key={j}>{+v.toFixed(3)}</td>)}<td>{label(row.y)}</td></tr>
          ))}</tbody>
        </table>
      </div>
      {d.rows.length > limit && <button className="link" onClick={() => setLimit(limit + 50)}>더 보기</button>}
    </div>
  );
}
