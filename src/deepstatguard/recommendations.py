"""Translate observed flags into actionable, non-certifying guidance."""


def recommendations(result):
    out=[]
    def add(priority,topic,action):out.append(dict(priority=priority,topic=topic,action=action))
    if result['inference_blockers']:
        add('high','Evaluation design','Resolve the listed independence and provenance blockers. Use a fresh independent test set or a justified cluster/time-aware analysis before making inferential claims.')
    flags={x['code']:x for x in result['findings']}
    for key in ('exact_overlap','id_overlap','group_overlap','time_order'):
        if flags.get(key,{}).get('status')=='warning':
            add('high','Split integrity',f'Review {key.replace("_"," ")} and document the sampling unit and split procedure before trusting held-out performance.')
    if flags.get('class_balance',{}).get('status')=='warning':
        add('medium','Class coverage','Report per-class support and confusion matrix; choose application-specific metrics and collect more underrepresented test observations if necessary.')
    if result['task']=='classification':
        n=result['data'].get('approx_test_n_for_accuracy_precision')
        if n and result['data']['n_test']<n:
            add('medium','Test precision',f'The test set is smaller than the conservative normal-approximation planning value of {n}. Review the observed interval and sampling design; this is not a training sample-size rule.')
        if 'calibration' not in result['metrics']:
            add('medium','Calibration','Export class probabilities and their exact column order to assess probability reliability.')
        else:
            add('review','Calibration','Inspect the reliability diagram and bin counts; evaluate calibration on independent data before using probability-based decisions.')
    gap=flags.get('generalization_gap',{}).get('value')
    if gap is not None and gap>0:
        add('review','Generalization','Training performance is better than test performance. Assess distribution shift, sample variability and validation learning curves before concluding overfitting.')
    if not result['comparisons']:
        add('medium','Baselines','Pre-specify simple baselines and compare on the same independent held-out units; avoid selecting baselines after seeing the test outcomes.')
    else:
        add('review','Comparisons','Interpret paired effect estimates and uncertainty alongside adjusted p-values where available. Non-rejection does not establish equivalence.')
    if 'seed_stability' not in result:
        add('review','Training stability','Repeat training using pre-specified seeds and report all outcomes, not only the best run.')
    add('review','Reproducibility','Record data provenance, preprocessing fit scope, software versions, split identifiers and tuning protocol. These cannot be certified from predictions alone.')
    return out
