"""Invasion and launch-mix summary for logistics audit files.

    python3 analyze_invasions.py "/tmp/la/net/*.jsonl" ["other/glob*.jsonl" ...]
"""
import json,glob,collections,sys
for g in sys.argv[1:]:
    tot=collections.Counter(); sizes=[]; per_cycle=collections.Counter(); seatcycles=set()
    repeat=collections.Counter()
    for f in sorted(glob.glob(g)):
        L=[json.loads(x) for x in open(f)]
        P=L[0]['productionTicks']
        own=collections.defaultdict(set)
        for x in L:
            if x['type']=='stock': own[(x['seat'],x['tick']//P)]=set(int(k) for k in x['stars'])
        for x in L:
            if x['type']=='launch':
                c=x['tick']//P
                per_cycle[(x['phase'])]+=1; seatcycles.add((f,x['seat'],c))
                if x['phase']!='invasion': continue
                won=any(x['dest'] in own.get((x['seat'],k),()) for k in (c+1,c+2,c+3))
                small=x['ships']<=5
                tot['n']+=1; tot['won']+=won; tot['small']+=small; tot['small_won']+=small and won
                tot['ships']+=x['ships']; tot['ships_failed']+=x['ships']*(not won)
                repeat[(f,x['seat'],x['dest'])]+=1
    n=len(seatcycles)
    print(g, 'seat-cycles',n, {k: round(v/n,2) for k,v in per_cycle.items()}, 'launches per seat-cycle')
    print('  invasion launches',tot['n'],'target captured within 3 cycles',round(tot['won']/tot['n'],2),'<=5 ships',round(tot['small']/tot['n'],2),'of those captured',round(tot['small_won']/max(1,tot['small']),2),'ships on launches whose target was not taken',round(tot['ships_failed']/tot['ships'],2))
    r=list(repeat.values()); print('  launches per (seat,target) over game: mean',round(sum(r)/len(r),2),'targets hit >=5 times',sum(1 for v in r if v>=5),'of',len(r))
