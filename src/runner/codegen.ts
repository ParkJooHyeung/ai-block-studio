/** 실행 계획 → 파이썬과 비슷한 읽기 전용 코드 (텍스트 코드 보기) */
import type { Plan, PlanStep } from './plan';

const q = (v: unknown) => JSON.stringify(String(v ?? ''));

function line(s: PlanStep, ind: string, out: string[]) {
  const a = s.args;
  const body = (name: string) => {
    const b = s.body?.[name] ?? [];
    if (!b.length) out.push(`${ind}    pass`);
    b.forEach((c) => line(c, ind + '    ', out));
  };
  switch (s.op) {
    case 'flow_repeat': out.push(`${ind}for step in range(1, ${a.TIMES} + 1):`); body('DO'); return;
    case 'flow_every': out.push(`${ind}if step % ${a.N} == 0:`); body('DO'); return;
    case 'data_sample': out.push(`${ind}data = load_sample(${q(a.NAME)})`); return;
    case 'data_generate': out.push(`${ind}data = make_points(${q(a.KIND)}, n=${a.N}, noise=${a.NOISE})`); return;
    case 'data_csv': out.push(`${ind}data = read_csv(${q(a.FILE)}, label=${q(a.LABEL)})`); return;
    case 'data_features': out.push(`${ind}data = data[[${[a.F1, a.F2].filter((v) => String(v ?? '').trim()).map(q).join(', ')}]]`); return;
    case 'data_normalize': out.push(`${ind}data = standardize(data)   # (x - 평균) / 표준편차`); return;
    case 'data_split': out.push(`${ind}train, ${a.AS === 'validation' ? 'val' : 'test'} = split(data, train_ratio=${Number(a.RATIO) / 100})`); return;
    case 'data_take': out.push(`${ind}train = train.sample(${a.N})`); return;
    case 'data_webcam': out.push(`${ind}images[${q(a.CLASS)}] = webcam_photos(${q(a.CLASS)})`); return;
    case 'model_knn': out.push(`${ind}model = KNeighbors(k=${a.K})`); return;
    case 'model_linear': out.push(`${ind}model = Line()            # 예측 = w * x + b`); return;
    case 'model_nn': {
      out.push(`${ind}model = NeuralNet([`);
      for (const l of s.body?.LAYERS ?? []) {
        if (l.op === 'model_layer') out.push(`${ind}    Dense(${l.args.UNITS}, activation=${q(l.args.ACT)}),`);
        if (l.op === 'model_l2') out.push(`${ind}    # L2 정규화 ${l.args.L2}`);
      }
      out.push(`${ind}    Output(classes),`, `${ind}])`);
      return;
    }
    case 'model_transfer': out.push(`${ind}model = Transfer(base="MobileNet", head=Dense(classes))`); return;
    case 'train_config': out.push(`${ind}model.compile(loss=${q(a.LOSS)}, learning_rate=${a.LR})`); return;
    case 'train_fit': out.push(`${ind}model.fit(train)`); return;
    case 'train_epochs': out.push(`${ind}model.fit(train, epochs=${a.EPOCHS})`); return;
    case 'train_step': out.push(`${ind}model.step(train)          # 새 값 = 지금 값 - 학습률 * 기울기`); return;
    case 'eval_accuracy': out.push(`${ind}print(accuracy(model, test))`); return;
    case 'eval_confusion': out.push(`${ind}show(confusion_matrix(model, test))`); return;
    case 'vis_table': out.push(`${ind}show(data)`); return;
    case 'vis_scatter': out.push(`${ind}scatter(data)`); return;
    case 'vis_fit_line': out.push(`${ind}plot_line(model, data)`); return;
    case 'vis_boundary': out.push(`${ind}plot_boundary(model, data)`); return;
    case 'vis_loss_curve': out.push(`${ind}plot_loss(history)`); return;
    case 'vis_contour': out.push(`${ind}plot_loss_contour(model)`); return;
    case 'vis_network': out.push(`${ind}draw_network(model)`); return;
    case 'vis_live': out.push(`${ind}live_predict(model, webcam)`); return;
    case 'vis_say': out.push(`${ind}say(${q(a.TEXT)})`); return;
    default: out.push(`${ind}# ${s.op}`);
  }
}

export function planToCode(plan: Plan): string {
  const out: string[] = ['# 블록을 코드로 읽어 보기 (읽기 전용)'];
  plan.steps.forEach((s) => line(s, '', out));
  return out.join('\n');
}
