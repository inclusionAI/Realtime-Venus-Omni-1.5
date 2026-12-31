"""Separate word ownership from physical spill penalties in aligned speech."""
from collections import Counter
from itertools import groupby
from dataclasses import asdict
import math
from match_slots import _match_slot_index,build_matching as legacy_match,_sort_dict_chunks
from word_timing import excerpts,clean
VERSION='native-word-v2'

def build_word_matching(slots,chunks):
    # This baseline is computed on the uncut playback envelopes, not on each fragment.
    old=legacy_match(slots,chunks)
    rows=[dict(s,all_chunks=[],early_chunks=[],core_chunks=[]) for s in slots]
    for row,ref in zip(rows,old['slots']):
        row['physical_ends']=[q['end'] for q in ref['all_chunks']]
    counters=Counter();outside=[];moves=[]
    previous={};uniq=set()
    for j,oldslot in enumerate(old['slots']):
        for phase in ('all','early','core'):
            for part in oldslot[phase+'_chunks']:
                source=part.get('source_chunk_id',part['chunk_id'])
                previous.setdefault(source,[]).append((phase,part))
    def phase_for(t,owner):
        return 'early' if t<rows[owner]['t_a'] else 'core'
    for ch in chunks:
        if ch.chunk_id in uniq:raise ValueError('Duplicate chunk id')
        uniq.add(ch.chunk_id)
        initial=_match_slot_index(slots,ch.start)
        words=ch.aligned_words
        if not words:
            if clean(ch.text):raise ValueError('Word alignment required for Native Audio')
            continue
        counters['words']+=len(words)
        owners=[];last=-math.inf
        for w in words:
            t=w['start']
            if not (math.isfinite(t) and math.isfinite(w['end']) and last<=t and ch.start<=t<=w['end']<=ch.end):
                raise ValueError('Run PCM timestamp validation before Native Audio matching')
            last=t;owners.append(_match_slot_index(slots,t))
        # Preserve every field of the legacy path where the partition is already correct.
        same=all(k==initial for k in owners)
        if same and initial is not None:
            for phase,part in previous[ch.chunk_id]:
                if phase!='all' and any(phase_for(w['start'],initial)!=phase for w in part['aligned_words']):
                    same=False;break
        if same and initial is not None:
            for phase,part in previous[ch.chunk_id]:
                rows[initial][phase+'_chunks'].append(part)
            counters['assigned_words']+=len(words)
            continue
        blocks=[(idx,list(ids)) for idx,ids in groupby(range(len(words)),lambda i:owners[i])]
        sentences=excerpts(ch.text,words,[ids for _,ids in blocks])
        if any(idx!=initial for idx in owners):counters['repartitioned_chunks']+=1
        for n,((idx,ids),text) in enumerate(zip(blocks,sentences)):
            ws=[words[i] for i in ids]
            if idx is None:
                counters['outside_words']+=len(ids)
                outside.append(dict(source=ch.chunk_id,indices=ids,words=ws))
                continue
            row=rows[idx];boundary=row['t_a']
            if idx!=initial:
                counters['moved_words']+=len(ws)
                moves.append(dict(source=ch.chunk_id,word_range=[ids[0],ids[-1]+1],
                        old_slot=None if initial is None else rows[initial]['slot_id'],new_slot=row['slot_id'],
                        start=ws[0]['start'],end=max(w['end'] for w in ws),text=text))
            counters['assigned_words']+=len(ws)
            # Local context ends at this slot's ownership boundary, even for nested re-entry.
            key=f'{ch.chunk_id}/run{n}'
            left=ws[0]['start'];right=max(w['end'] for w in ws)
            groups=[(phase,list(ix)) for phase,ix in groupby(range(len(ws)),lambda i:phase_for(ws[i]['start'],idx))]
            all_part=dict(chunk_id=key,original_chunk_id=ch.chunk_id,start=left,end=right,text=text,
                         aligned_words=ws,phase=groups[0][0],spill=right>row['end'],cross_boundary=len(groups)>1)
            row['all_chunks'].append(all_part)
            parts=excerpts(text,ws,[g for _,g in groups])
            for (phase,ix),part in zip(groups,parts):
                tokens=[ws[i] for i in ix]
                frag=dict(all_part,chunk_id=key+'/'+phase,source_chunk_id=key,phase=phase,
                          start=tokens[0]['start'],end=max(w['end'] for w in tokens),
                          text=part,full_text=text,aligned_words=tokens)
                frag['spill']=frag['end']>row['end']
                row[phase+'_chunks'].append(frag)
    for row,ref in zip(rows,old['slots']):
        for phase in ('all','early','core'):
            parts=_sort_dict_chunks(row[phase+'_chunks'])
            row[phase+'_chunks']=parts
            if phase!='all':
                row['text_'+phase]=''.join(q['text'] for q in parts).strip()
                row['num_'+phase]=len(parts)
        row['num_chunks']=len(row['all_chunks'])
        row['num_spill']=ref['num_spill']
        row['num_cross_boundary_chunks']=sum(q['cross_boundary'] for q in row['all_chunks'])
        if sum(len(q['aligned_words']) for q in row['all_chunks'])!=sum(len(q['aligned_words']) for q in row['early_chunks']+row['core_chunks']):
            raise ValueError('Tokens duplicated or lost during phase split')
    if counters['words']!=counters['assigned_words']+counters['outside_words']:
        raise ValueError('Word accounting error')
    summary=dict(old['summary'],matching=VERSION,assigned_runs=sum(r['num_chunks'] for r in rows),
                 num_cross_boundary_chunks=sum(r['num_cross_boundary_chunks'] for r in rows),**counters)
    # Count off-slot responses and spill using the original chunk starts/ends exactly once.
    return dict(slots=rows,unmatched_chunks=old['unmatched_chunks'],summary=summary,moves=moves,outside=outside)
