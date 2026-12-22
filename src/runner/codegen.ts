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
        if (l.op === 'layer_conv') out.push(`${ind}    Conv2D(${l.args.FILTERS}, kernel=${l.args.SIZE}, activation=${q(l.args.ACT)}),`);
        if (l.op === 'layer_pool') out.push(`${ind}    MaxPool(${l.args.SIZE}),`);
        if (l.op === 'layer_flatten') out.push(`${ind}    Flatten(),`);
        if (l.op === 'layer_residual') out.push(`${ind}    Residual(${l.args.UNITS}, shortcut=${l.args.SKIP === 'off' ? 'False' : 'True'}),`);
        if (l.op === 'layer_repeat') out.push(`${ind}    *[${(l.body?.DO ?? []).map((x) => x.op === 'layer_residual' ? `Residual(${x.args.UNITS}, shortcut=${x.args.SKIP === 'off' ? 'False' : 'True'})` : x.op).join(', ')}] * ${l.args.TIMES},`);
      }
      out.push(`${ind}    Output(classes),`, `${ind}])`);
      return;
    }
    case 'data_shift': out.push(`${ind}${a.ON === 'test' ? 'test' : 'data'} = shift_pixels(${a.ON === 'test' ? 'test' : 'data'}, max_px=${a.PX})`); return;
    case 'data_seq_task': out.push(`${ind}data = memory_task(${q(a.KIND)}, length=${a.LEN})`); return;
    case 'model_pretrained': out.push(`${ind}model = load_pretrained(${q(a.NAME)})`); return;
    case 'model_yolo': out.push(`${ind}model = TinyYOLO(grid=${a.GRID})     # 칸마다 (신뢰도, x, y, w, h, 종류)`); return;
    case 'model_seq': out.push(`${ind}model = ${a.CELL === 'lstm' ? 'LSTM' : 'RNN'}(hidden=${a.HIDDEN})`); return;
    case 'detect_slide': out.push(`${ind}boxes = sliding_window(model, test_images, window=${a.WIN}, stride=${a.STRIDE})`); return;
    case 'detect_run': out.push(`${ind}boxes = model.detect(test_images)    # 정리 전 후보`); return;
    case 'detect_conf': out.push(`${ind}boxes = [b for b in boxes if b.score >= ${a.CONF}]`); return;
    case 'detect_nms': out.push(`${ind}boxes = nms(boxes, iou_threshold=${a.IOU})`); return;
    case 'eval_iou': out.push(`${ind}print(mean_iou(boxes, true_boxes))`); return;
    case 'eval_detect': out.push(`${ind}print(precision_recall(boxes, true_boxes, iou=0.5))`); return;
    case 'eval_by_length': out.push(`${ind}print(accuracy_by_distance(model, test))`); return;
    case 'gen_text': out.push(`${ind}print(model.generate(${q(a.START)}, n=${a.N}, temperature=${a.TEMP}))`); return;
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
    case 'layer_dropout': out.push(`${ind}Dropout(${a.RATE})`); return;
    case 'sys_backend': out.push(`${ind}set_device(${q(a.DEVICE)})`); return;
    case 'eval_time': out.push(`${ind}print(history.ms_per_epoch)`); return;
    case 'data_words': out.push(`${ind}corpus = build_vocab(data, min_count=${a.MIN})`); return;
    case 'model_word2vec': out.push(`${ind}model = Word2Vec(dim=${a.DIM}, window=${a.WINDOW})`); return;
    case 'vis_embedding': out.push(`${ind}plot_word_map(model)`); return;
    case 'eval_similar': out.push(`${ind}print(model.most_similar(${q(a.WORD)}, k=${a.K}))`); return;
    case 'eval_pair': out.push(`${ind}print(model.similarity(${q(a.A)}, ${q(a.B)}))`); return;
    case 'eval_analogy': out.push(`${ind}print(model.analogy(${q(a.A)}, ${q(a.B)}, ${q(a.C)}))`); return;
    case 'data_date_task': out.push(`${ind}data = make_date_task(n=${a.N})`); return;
    case 'model_seq2seq': out.push(`${ind}model = Seq2Seq(hidden=${a.HIDDEN}, attention=${a.ATTN === 'on' ? 'True' : 'False'})`); return;
    case 'vis_attention': out.push(`${ind}plot_attention(model, test[0])`); return;
    case 'eval_translate': out.push(`${ind}print(model.translate(${q(a.TEXT)}))`); return;
    case 'model_transformer': out.push(`${ind}model = GPT(layers=${a.DEPTH}, heads=${a.HEADS}, dim=${a.DIM}, positional=${a.POS === 'on' ? 'True' : 'False'})`); return;
    case 'vis_attention_heads': out.push(`${ind}plot_attention_heads(model, data.text[0])`); return;
    case 'tok_bpe': out.push(`${ind}tokenizer = BPE(merges=${a.MERGES}).fit(data)`); return;
    case 'vis_tokens': out.push(`${ind}print(tokenizer.tokenize(${q(a.TEXT)}))`); return;
    case 'exp_scaling':
      out.push(`${ind}for dim in [${a.SIZES}]:`);
      (s.body?.DO ?? []).forEach((c) => line(c, ind + '    ', out));
      out.push(`${ind}    results.append((model.num_params(), model.loss))`); return;
    case 'vis_scaling': out.push(`${ind}plot_size_vs_loss(results)`); return;
    case 'model_gan': out.push(`${ind}model = GAN(generator=${a.G}, discriminator=${a.D})`); return;
    case 'train_gan': out.push(`${ind}model.fit(train, steps=${a.STEPS})  # 판별자 한 번, 생성자 한 번씩 번갈아`); return;
    case 'vis_samples': out.push(`${ind}scatter(model.sample(500), data)`); return;
    case 'diff_noise': out.push(`${ind}T = ${a.STEPS}  # 노이즈 단계 수`); return;
    case 'model_denoiser': out.push(`${ind}model = Denoiser(units=${a.UNITS}, timesteps=T)`); return;
    case 'diff_sample': out.push(`${ind}samples = model.sample(${a.N})  # x_T 에서 x_0 까지 되돌리기`); return;
    case 'vis_diffusion': out.push(`${ind}plot_diffusion_steps(data, samples)`); return;
    case 'model_vit': out.push(`${ind}model = ViT(patch=${a.PATCH}, layers=${a.DEPTH}, heads=${a.HEADS}, dim=${a.DIM})`); return;
    case 'vis_patches': out.push(`${ind}show_patches(data[0], size=7)`); return;
    case 'pretrain_lm': out.push(`${ind}model = Transformer(objective=${q(a.KIND)}).fit(data, epochs=${a.EPOCHS})  # 사전학습`); return;
    case 'eval_fill': out.push(`${ind}print(model.fill_mask(${q(a.TEXT)}))`); return;
    case 'data_label_task': out.push(`${ind}data = label_sentences(data, task=${q(a.TASK)})`); return;
    case 'model_finetune': out.push(`${ind}model.add_classifier_head(freeze_body=${a.FREEZE === 'on' ? 'True' : 'False'})`); return;
    case 'model_vae': out.push(`${ind}model = VAE(latent=${a.LATENT}, units=${a.UNITS}, kl=${a.KL === 'on' ? 'True' : 'False'})`); return;
    case 'vis_recon': out.push(`${ind}show(test[:8], model.reconstruct(test[:8]))`); return;
    case 'vis_latent': out.push(`${ind}scatter(model.encode(test), color=test.labels)`); return;
    case 'gen_from_latent': out.push(`${ind}show_grid(model.decode(latent_grid()))`); return;
    case 'cond_label': out.push(`${ind}model.conditional = True  # 숫자 이름표를 조건으로`); return;
    case 'diff_sample_cond': out.push(`${ind}images = model.sample(${a.N}, label=${a.LABEL}, guidance=${a.GUIDE})`); return;
    case 'lora_freeze': out.push(`${ind}model.freeze()`); return;
    case 'lora_adapter': out.push(`${ind}model.add_lora(rank=${a.RANK})`); return;
    case 'eval_trainable': out.push(`${ind}print(model.count_params(trainable_only=True))`); return;
    case 'eval_style': out.push(`${ind}print(polite_rate(model.generate_many("저는", 20)))`); return;
    case 'pref_collect': out.push(`${ind}pairs = collect_preferences(model, n=${a.N}, mode=${q(a.MODE)})`); return;
    case 'train_dpo': out.push(`${ind}model = dpo(model, pairs, beta=${a.BETA}, steps=${a.STEPS})`); return;
    case 'vis_compare': out.push(`${ind}compare(before_answers, model.generate_many("저는", 20))`); return;
    case 'eval_preference': out.push(`${ind}print(preference_win_rate(model))`); return;
    case 'detect_propose': out.push(`${ind}boxes = propose_regions(images, max=${a.MAX})  # 선택적 탐색처럼 후보 영역 뽑기`); return;
    case 'detect_classify': out.push(`${ind}boxes = [model.predict(crop(img, b)) for b in boxes]  # 영역마다 분류, 배경은 버림`); return;
    case 'data_segment': out.push(`${ind}data = make_segmentation(n=${a.N})  # 픽셀마다 정답 번호`); return;
    case 'model_unet': out.push(`${ind}model = UNet(levels=${a.LEVELS}, filters=${a.FILTERS}, skip=${a.SKIP !== 'off' ? 'True' : 'False'})`); return;
    case 'vis_segment': out.push(`${ind}plot_masks(model.segment(test.images[:6]))`); return;
    case 'eval_seg': out.push(`${ind}print(mean_iou(model.segment(test.images), test.masks))`); return;
    case 'data_caption_pairs': out.push(`${ind}data = make_caption_pairs(${q(a.KIND)})  # (그림, 설명 문장) 짝`); return;
    case 'model_clip': out.push(`${ind}model = CLIP(image_encoder=CNN(), text_encoder=CharEncoder(), dim=${a.DIM})  # 대조 학습`); return;
    case 'eval_retrieve': out.push(`${ind}hits = model.retrieve(${q(String(a.TEXT))}, test.images, k=8)`); return;
    case 'eval_zero_shot': out.push(`${ind}print(model.zero_shot(test.images, prompts=class_sentences))`); return;
    case 'model_flow': out.push(`${ind}model = FlowMatching(hidden=${a.UNITS})  # 노이즈→데이터 속도장 학습`); return;
    case 'flow_sample': out.push(`${ind}points = model.sample(${a.N}, steps=${a.STEPS})  # 오일러 걸음`); return;
    case 'vis_paths': out.push(`${ind}plot_paths(points.paths)`); return;
    case 'data_video': out.push(`${ind}data = make_moving_shapes(n=${a.N}, frames=${a.FRAMES})`); return;
    case 'vis_spacetime': out.push(`${ind}patches = spacetime_patches(data, size=${a.PATCH}, frames=${a.TPATCH})`); return;
    case 'model_video_denoiser': out.push(`${ind}model = VideoDenoiser(hidden=${a.UNITS}, joint_frames=${a.JOINT !== 'off' ? 'True' : 'False'})`); return;
    case 'vis_video': out.push(`${ind}play(videos)`); return;
    case 'rag_index': out.push(`${ind}index = build_index(load_glossary(), embedding=${q(String(a.EMB ?? 'tfidf_char2'))})`); return;
    case 'rag_search': out.push(`${ind}hits = index.search(${q(String(a.QUESTION))}, k=${a.K})`, `${ind}prompt = make_prompt(question, hits)  # 찾은 문단을 근거로`); return;
    case 'rag_eval': out.push(`${ind}print(hit_at_k(index, questions, k=${a.K}))`); return;
    case 'model_ssm': out.push(`${ind}model = StateSpaceModel(state=${a.STATE}, selective=${a.SELECTIVE !== 'off' ? 'True' : 'False'})  # Mamba 계열`); return;
    case 'eval_cost': out.push(`${ind}print(time_per_sequence(model, test))`); return;
    case 'model_detr': out.push(`${ind}model = DETR(queries=${a.QUERIES})  # 쿼리마다 상자 하나, 헝가리안 매칭`); return;
    case 'vis_queries': out.push(`${ind}plot_queries(model, test.images[:4])`); return;
    case 'model_captioner': out.push(`${ind}model = Captioner(vision=CNN(), image_tokens=${a.TOKENS}, bridge=${a.BRIDGE !== 'off' ? 'True' : 'False'}, decoder=TinyGPT())`); return;
    case 'gen_caption': out.push(`${ind}print(model.caption(test.images[:8]))`); return;
    case 'eval_caption': out.push(`${ind}print(caption_accuracy(model, test))`); return;
    case 'data_mic': out.push(`${ind}data.add(record_mic(${q(String(a.CLASS))}))  # 낱말 녹음 → 멜 그림`); return;
    case 'vis_mel': out.push(`${ind}plot_mel(data)`); return;
    case 'vis_live': out.push(`${ind}listen_live(model)`); return;
    case 'gen_llm': case 'vis_next_token': case 'seg_prompt': case 'asr_transcribe': out.push(`${ind}# ${s.op} (교사 시연)`); return;
    case 'model_moe': out.push(`${ind}model = MoETransformer(experts=${a.EXPERTS}, top_k=${a.TOPK}, dim=${a.DIM})`); return;
    case 'vis_router': out.push(`${ind}plot_router(model, data.text[0])`); return;
    case 'data_arith_task': out.push(`${ind}data = make_addition(digits=${a.DIGITS})`); return;
    case 'train_mode': out.push(`${ind}data = data.with_mode(${q(a.MODE)})  # direct = 바로 답, steps = 풀이 쓰기`); return;
    case 'train_rl': out.push(`${ind}model = reinforce(model, train, reward=check_answer, steps=${a.STEPS})`); return;
    case 'quantize': out.push(`${ind}model.quantize(bits=${a.BITS})`); return;
    case 'eval_size': out.push(`${ind}print(model.size_kb())`); return;
    case 'aug_pair': out.push(`${ind}augment = RandomShift(${a.SHIFT}) + Noise(${a.NOISE})`); return;
    case 'model_contrastive': out.push(`${ind}model = SimCLR(dim=${a.DIM}, augment=augment)`); return;
    case 'eval_linear_probe': out.push(`${ind}print(linear_probe(model, train, test, labels=${a.N}))`); return;
    default: out.push(`${ind}# ${s.op}`);
  }
}

export function planToCode(plan: Plan): string {
  const out: string[] = ['# 블록을 코드로 읽어 보기 (읽기 전용)'];
  plan.steps.forEach((s) => line(s, '', out));
  return out.join('\n');
}
