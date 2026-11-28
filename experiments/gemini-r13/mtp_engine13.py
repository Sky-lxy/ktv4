"""Greedy MTP-1 controller. Verification returns a journal for the second position."""
from dataclasses import dataclass

@dataclass
class Step:
    ids: list
    accepted: bool
    forced: bool
    position: int

class GreedyMTP:
    def __init__(self, target, draft):
        self.target=target
        self.draft=draft

    def begin(self,prompt):
        hidden,first=self.target.prefill(prompt)
        self.position=len(prompt)
        self.current=first
        self.proposed=self.draft.prefill(hidden,[*prompt[1:],first])
        return first

    def step(self,remaining,force_reject=False):
        if remaining<1:raise ValueError('no output budget')
        pos=self.position
        hidden,ids,journal=self.target.verify(pos,[self.current,self.proposed])
        accepted=not force_reject and self.proposed==ids[0]
        if accepted:
            emitted=[self.proposed,ids[1]]
            self.proposed=self.draft.advance(pos,hidden,emitted)
        else:
            self.target.rollback(journal)
            emitted=[ids[0]]
            self.proposed=self.draft.advance(pos,hidden[:,:1],emitted)
        self.current=emitted[-1]
        self.position+=len(emitted)
        return Step(emitted[:remaining],accepted,force_reject,pos)

