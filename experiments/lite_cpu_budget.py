"""Monitored CPU consumption, not physical CPU isolation."""
from collections import deque
class CPUWindow:
    def __init__(self,seconds=10.0,maximum=1.05):
        self.seconds=seconds;self.maximum=maximum;self.points=deque()
    def observe(self,t,cpu):
        if self.points and (t<=self.points[-1][0] or cpu<self.points[-1][1]):
            raise RuntimeError('nonmonotonic CPU telemetry')
        self.points.append((t,cpu));cut=t-self.seconds
        while len(self.points)>2 and self.points[1][0]<=cut:self.points.popleft()
        if self.points[0][0]>cut:return None
        a,b=self.points[0],self.points[1]
        baseline=a[1]+(b[1]-a[1])*(cut-a[0])/(b[0]-a[0])
        return (cpu-baseline)/self.seconds
