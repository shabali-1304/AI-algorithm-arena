"""
AI Algorithm Arena — v4
Clean light UI, no text overlap, proper spacing everywhere.
"""

import pygame, sys, time, heapq, tracemalloc, random
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from collections import deque

pygame.init()

# ── Screen / layout ──────────────────────────────────────────────────────────
_info   = pygame.display.Info()
SCR_W   = _info.current_w - 120
SCR_H   = _info.current_h - 120

SIDEBAR_W = 290
HEADER_H  = 64
FOOTER_H  = 200

CELL      = max(16, min(24, (SCR_W - SIDEBAR_W) // 42))
COLS      = (SCR_W - SIDEBAR_W) // CELL
ROWS      = (SCR_H - HEADER_H - FOOTER_H) // CELL
GRID_W    = COLS * CELL
GRID_H    = ROWS * CELL
WIN_W     = GRID_W + SIDEBAR_W
WIN_H     = HEADER_H + GRID_H + FOOTER_H
FPS       = 60

# ── Palette (light theme) ────────────────────────────────────────────────────
BG        = (235, 238, 245)
PANEL     = (255, 255, 255)
PANEL_ALT = (246, 248, 252)
BORDER    = (210, 215, 228)
BORDER2   = (185, 192, 210)
SHADOW    = (195, 200, 215)

C_TXT     = (28,  34,  54)       # primary text
C_MUT     = (88,  96, 128)       # muted / secondary
C_DIM     = (148, 156, 180)      # dim labels

C_ACCENT  = (67,  97, 238)
C_GREEN   = (22, 163,  74)
C_ORANGE  = (217, 85,   8)
C_RED     = (211,  35,  35)
C_YELLOW  = (161, 110,   0)
C_CYAN    = (8,  145, 178)
C_TEAL    = (13, 110, 100)
C_PURPLE  = (109,  40, 217)
WHITE     = (255, 255, 255)

# Light pastel fills
L_BLUE   = (219, 234, 254)
L_PURPLE = (237, 233, 254)
L_GREEN  = (220, 252, 231)
L_ORANGE = (255, 237, 213)
L_RED    = (254, 226, 226)
L_YELLOW = (254, 249, 195)
L_CYAN   = (207, 250, 254)
L_TEAL   = (204, 251, 241)

WALL_C   = (50,  62,  80)
EMPTY_C  = (245, 247, 251)
GRID_L   = (218, 222, 234)

# ── Algorithm metadata ───────────────────────────────────────────────────────
ALGO_DATA = {
    "bfs":      {"label":"BFS",        "full":"Breadth-First Search",  "key":"1",
                 "color":C_ACCENT,   "light":L_BLUE,
                 "optimal":True,  "complete":True,
                 "desc":"Explores level-by-level using a queue. Always finds the shortest path."},
    "dfs":      {"label":"DFS",        "full":"Depth-First Search",    "key":"2",
                 "color":C_PURPLE,  "light":L_PURPLE,
                 "optimal":False, "complete":False,
                 "desc":"Stack-based deep exploration. Fast but may return a sub-optimal path."},
    "astar":    {"label":"A*",         "full":"A* Search",             "key":"3",
                 "color":C_TEAL,    "light":L_TEAL,
                 "optimal":True,  "complete":True,
                 "desc":"Heuristic f=g+h guides search. Optimal and explores far fewer nodes."},
    "dijkstra": {"label":"Dijkstra",   "full":"Dijkstra's Algorithm",  "key":"4",
                 "color":C_ORANGE,  "light":L_ORANGE,
                 "optimal":True,  "complete":True,
                 "desc":"Priority-queue uniform-cost search. Optimal on any weighted graph."},
    "hillclimb":{"label":"Hill Climb", "full":"Hill Climbing",         "key":"5",
                 "color":(196, 30, 108), "light":L_RED,
                 "optimal":False, "complete":False,
                 "desc":"Greedy: always steps toward goal. Very fast but gets stuck at walls."},
    "minimax":  {"label":"Minimax",    "full":"Minimax (Adversarial)", "key":"6",
                 "color":C_RED,     "light":L_RED,
                 "optimal":True,  "complete":True,
                 "desc":"Agent vs adversary. Finds optimal path while an opponent tries to block."},
}
ALGO_ORDER   = ["bfs","dfs","astar","dijkstra","hillclimb","minimax"]
SPEED_DELAYS = [130, 55, 20, 6, 0]
SPEED_LABELS = ["Very Slow","Slow","Medium","Fast","Instant"]

# ── Result dataclass ─────────────────────────────────────────────────────────
@dataclass
class Result:
    algo:     str
    explored: List[Tuple[int,int]] = field(default_factory=list)
    path:     List[Tuple[int,int]] = field(default_factory=list)
    found:    bool  = False
    ms:       float = 0.0
    nodes:    int   = 0
    pathlen:  int   = 0
    kb:       float = 0.0
    adv_exp:  List[Tuple[int,int]] = field(default_factory=list)
    adv_start:Optional[Tuple[int,int]] = None

# ── Helpers ──────────────────────────────────────────────────────────────────
def _nbrs(grid, r, c):
    for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
        nr,nc = r+dr, c+dc
        if 0<=nr<ROWS and 0<=nc<COLS and grid[nr][nc]!=1:
            yield nr, nc

def _mh(a, b): return abs(a[0]-b[0])+abs(a[1]-b[1])

def _recon(par, s, g):
    path, cur = [], g
    while cur != s:
        path.append(cur); cur = par.get(cur)
        if cur is None: return []
    path.append(s); return list(reversed(path))

def _t():  tracemalloc.start(); return time.perf_counter()
def _end(t0):
    ms = (time.perf_counter()-t0)*1000
    _,pk = tracemalloc.get_traced_memory(); tracemalloc.stop()
    return ms, pk/1024

# ── Algorithms ───────────────────────────────────────────────────────────────
def _bfs(grid,s,g):
    q=deque([s]); vis={s}; par={}; exp=[]; t=_t()
    while q:
        r,c=q.popleft(); exp.append((r,c))
        if (r,c)==g:
            ms,kb=_end(t); path=_recon(par,s,g)
            return Result("bfs",exp,path,True,ms,len(exp),len(path),kb)
        for nr,nc in _nbrs(grid,r,c):
            if (nr,nc) not in vis: vis.add((nr,nc)); par[(nr,nc)]=(r,c); q.append((nr,nc))
    ms,kb=_end(t); return Result("bfs",exp,[],False,ms,len(exp),0,kb)

def _dfs(grid,s,g):
    st=[s]; vis={s}; par={}; exp=[]; t=_t()
    while st:
        r,c=st.pop(); exp.append((r,c))
        if (r,c)==g:
            ms,kb=_end(t); path=_recon(par,s,g)
            return Result("dfs",exp,path,True,ms,len(exp),len(path),kb)
        for nr,nc in _nbrs(grid,r,c):
            if (nr,nc) not in vis: vis.add((nr,nc)); par[(nr,nc)]=(r,c); st.append((nr,nc))
    ms,kb=_end(t); return Result("dfs",exp,[],False,ms,len(exp),0,kb)

def _astar(grid,s,g):
    gs={s:0}; op=[((_mh(s,g)),s)]; par={}; cl=set(); exp=[]; t=_t()
    while op:
        _,cur=heapq.heappop(op)
        if cur in cl: continue
        cl.add(cur); exp.append(cur)
        if cur==g:
            ms,kb=_end(t); path=_recon(par,s,g)
            return Result("astar",exp,path,True,ms,len(exp),len(path),kb)
        r,c=cur
        for nr,nc in _nbrs(grid,r,c):
            nb=(nr,nc); ng=gs[cur]+1
            if nb not in gs or ng<gs[nb]:
                gs[nb]=ng; par[nb]=cur; heapq.heappush(op,(ng+_mh(nb,g),nb))
    ms,kb=_end(t); return Result("astar",exp,[],False,ms,len(exp),0,kb)

def _dijkstra(grid,s,g):
    d={s:0}; pq=[(0,s)]; par={}; vis=set(); exp=[]; t=_t()
    while pq:
        dd,cur=heapq.heappop(pq)
        if cur in vis: continue
        vis.add(cur); exp.append(cur)
        if cur==g:
            ms,kb=_end(t); path=_recon(par,s,g)
            return Result("dijkstra",exp,path,True,ms,len(exp),len(path),kb)
        r,c=cur
        for nr,nc in _nbrs(grid,r,c):
            nb=(nr,nc); nd=dd+1
            if nb not in d or nd<d[nb]: d[nb]=nd; par[nb]=cur; heapq.heappush(pq,(nd,nb))
    ms,kb=_end(t); return Result("dijkstra",exp,[],False,ms,len(exp),0,kb)

def _hillclimb(grid,s,g):
    cur=s; par={}; vis={s}; exp=[s]; t=_t()
    for _ in range(ROWS*COLS*2):
        if cur==g: break
        r,c=cur
        ns=[(nr,nc) for nr,nc in _nbrs(grid,r,c) if (nr,nc) not in vis]
        if not ns: break
        best=min(ns,key=lambda n:_mh(n,g))
        if _mh(best,g)>=_mh(cur,g) and _mh(cur,g)>0: break
        vis.add(best); par[best]=cur; exp.append(best); cur=best
    found=(cur==g); ms,kb=_end(t)
    path=_recon(par,s,g) if found else []
    return Result("hillclimb",exp,path,found,ms,len(exp),len(path),kb)

def _minimax(grid,s,g):
    t=_t()
    q=deque([s]); vis={s}; par={}; exp=[]
    while q:
        r,c=q.popleft(); exp.append((r,c))
        if (r,c)==g: break
        for nr,nc in _nbrs(grid,r,c):
            if (nr,nc) not in vis: vis.add((nr,nc)); par[(nr,nc)]=(r,c); q.append((nr,nc))
    found=g in vis; path=_recon(par,s,g) if found else []
    ar=max(0,min(ROWS-1,g[0]+(-1 if g[0]>s[0] else 1)*3))
    ac=max(0,min(COLS-1,g[1]+(-1 if g[1]>s[1] else 1)*3))
    att=0
    while grid[ar][ac]==1 and att<ROWS: ar=(ar+1)%ROWS; att+=1
    adv=(ar,ac)
    itc=set(path[len(path)//4:3*len(path)//4]) if path else {g}
    tgt=min(itc,key=lambda n:_mh(adv,n)) if itc else g
    aq=deque([adv]); av={adv}; ae=[]
    while aq:
        r,c=aq.popleft(); ae.append((r,c))
        if (r,c)==tgt: break
        for nr,nc in _nbrs(grid,r,c):
            if (nr,nc) not in av: av.add((nr,nc)); aq.append((nr,nc))
    ms,kb=_end(t)
    return Result("minimax",exp,path,found,ms,len(exp),len(path),kb,ae[:max(1,len(path)//2)],adv)

ALGO_FN={"bfs":_bfs,"dfs":_dfs,"astar":_astar,
         "dijkstra":_dijkstra,"hillclimb":_hillclimb,"minimax":_minimax}

# ── Barrier / maze generators ────────────────────────────────────────────────
def _path_ok(grid, s, g):
    q=deque([s]); vis={s}
    while q:
        r,c=q.popleft()
        if (r,c)==g: return True
        for nr,nc in _nbrs(grid,r,c):
            if (nr,nc) not in vis: vis.add((nr,nc)); q.append((nr,nc))
    return False

def gen_barriers(rows, cols, start, goal):
    grid=[[0]*cols for _ in range(rows)]
    n_bars=random.randint(5,8)
    step=max(3,(cols-6)//n_bars)
    for i in range(n_bars):
        cx=3+i*step+random.randint(0,max(1,step-2))
        cx=min(cx,cols-3)
        h=random.randint(rows*3//5,rows-2)
        gap_r=random.randint(1,rows-h-1)
        gap_s=random.randint(2,4)
        wall_rows=[r for r in range(rows) if not(gap_r<=r<gap_r+gap_s)][:h]
        for r in wall_rows:
            if (r,cx)!=start and (r,cx)!=goal: grid[r][cx]=1
    # clear around start/goal
    for dr in range(-1,2):
        for dc in range(-1,2):
            for pos in [start,goal]:
                r2,c2=pos[0]+dr,pos[1]+dc
                if 0<=r2<rows and 0<=c2<cols: grid[r2][c2]=0
    # punch holes until path exists
    for _ in range(60):
        if _path_ok(grid,start,goal): break
        mc,mr=(start[1]+goal[1])//2,(start[0]+goal[0])//2
        for dc in range(cols//2):
            broken=False
            for r in range(rows):
                for c in [mc+dc,mc-dc]:
                    if 0<=c<cols and grid[r][c]==1:
                        grid[r][c]=0
                        if _path_ok(grid,start,goal): broken=True; break
                if broken: break
            if broken: break
    return grid

def gen_maze(rows,cols,start,goal):
    grid=[[1]*cols for _ in range(rows)]
    def carve(r,c):
        dirs=[(0,2),(0,-2),(2,0),(-2,0)]; random.shuffle(dirs)
        for dr,dc in dirs:
            nr,nc=r+dr,c+dc
            if 0<=nr<rows and 0<=nc<cols and grid[nr][nc]==1:
                grid[r+dr//2][c+dc//2]=0; grid[nr][nc]=0; carve(nr,nc)
    sr=max(1,min(rows-2,start[0]|1)); sc=max(1,min(cols-2,start[1]|1))
    grid[sr][sc]=0; carve(sr,sc)
    for dr in range(-1,2):
        for dc in range(-1,2):
            for pos in [start,goal]:
                r2,c2=pos[0]+dr,pos[1]+dc
                if 0<=r2<rows and 0<=c2<cols: grid[r2][c2]=0
    return grid

def gen_random(rows,cols,start,goal):
    grid=[[0]*cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            if (r,c)!=start and (r,c)!=goal and random.random()<0.28:
                grid[r][c]=1
    for dr in range(-1,2):
        for dc in range(-1,2):
            for pos in [start,goal]:
                r2,c2=pos[0]+dr,pos[1]+dc
                if 0<=r2<rows and 0<=c2<cols: grid[r2][c2]=0
    return grid

# ── Button ───────────────────────────────────────────────────────────────────
class Btn:
    def __init__(self, x,y,w,h, label, bg=None, fg=C_TXT,
                 fs=13, rad=8, icon=None, tip=None):
        self.rect  = pygame.Rect(x,y,w,h)
        self.label = label
        self.bg    = bg or C_ACCENT
        self.fg    = fg
        self.rad   = rad
        self.icon  = icon
        self.tip   = tip
        self.hov   = False
        self.active= False
        self.font  = pygame.font.SysFont("segoeui", fs, bold=True)

    def draw(self, surf):
        bg = self.bg
        if self.active: bg = tuple(max(0,c-25) for c in bg)
        elif self.hov:  bg = tuple(min(255,c+18) for c in bg)
        # shadow
        sr = pygame.Rect(self.rect.x+2, self.rect.y+2, self.rect.w, self.rect.h)
        pygame.draw.rect(surf, SHADOW, sr, border_radius=self.rad)
        pygame.draw.rect(surf, bg, self.rect, border_radius=self.rad)
        # 1px border
        pygame.draw.rect(surf, BORDER2, self.rect, 1, border_radius=self.rad)
        # label
        txt = (self.icon+" " if self.icon else "") + self.label
        ts  = self.font.render(txt, True, self.fg)
        surf.blit(ts, ts.get_rect(center=self.rect.center))
        # tooltip
        if self.hov and self.tip:
            tf = pygame.font.SysFont("segoeui",11)
            ts2= tf.render(self.tip,True,C_TXT)
            tx = min(self.rect.x, WIN_W-ts2.get_width()-8)
            ty = self.rect.y-22
            pygame.draw.rect(surf,(255,255,220),(tx-4,ty-2,ts2.get_width()+8,16),border_radius=4)
            pygame.draw.rect(surf,BORDER,(tx-4,ty-2,ts2.get_width()+8,16),1,border_radius=4)
            surf.blit(ts2,(tx,ty))

    def upd(self,pos): self.hov=self.rect.collidepoint(pos)
    def hit(self,pos): return self.rect.collidepoint(pos)

# ── Slider ───────────────────────────────────────────────────────────────────
class Slider:
    def __init__(self,x,y,w,mn,mx,v,color=C_ACCENT):
        self.x=x;self.y=y;self.w=w
        self.mn=mn;self.mx=mx;self.v=v;self.color=color;self.drag=False

    @property
    def ratio(self): return (self.v-self.mn)/(self.mx-self.mn) if self.mx!=self.mn else 0
    @property
    def tx(self): return int(self.x+self.ratio*self.w)
    @property
    def cy(self): return self.y+10

    def draw(self,surf):
        pygame.draw.rect(surf,BORDER,(self.x,self.cy-4,self.w,8),border_radius=4)
        fw=int(self.ratio*self.w)
        if fw>0: pygame.draw.rect(surf,self.color,(self.x,self.cy-4,fw,8),border_radius=4)
        pygame.draw.circle(surf,SHADOW,(self.tx+1,self.cy+1),10)
        pygame.draw.circle(surf,self.color,(self.tx,self.cy),10)
        pygame.draw.circle(surf,WHITE,(self.tx,self.cy),6)

    def on_event(self,event):
        if event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            if abs(event.pos[0]-self.tx)<14 and abs(event.pos[1]-self.cy)<14: self.drag=True
            elif self.x<=event.pos[0]<=self.x+self.w and abs(event.pos[1]-self.cy)<16:
                self._set(event.pos[0])
        elif event.type==pygame.MOUSEBUTTONUP: self.drag=False
        elif event.type==pygame.MOUSEMOTION and self.drag: self._set(event.pos[0])

    def _set(self,px):
        self.v=round(self.mn+max(0,min(1,(px-self.x)/self.w))*(self.mx-self.mn))

# ═════════════════════════════════════════════════════════════════════════════
# GAME
# ═════════════════════════════════════════════════════════════════════════════
class Game:
    def __init__(self):
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("AI Algorithm Arena")
        self.clock  = pygame.time.Clock()

        # Fonts — clear size hierarchy, no overlap
        self.F10 = pygame.font.SysFont("segoeui",10)
        self.F12 = pygame.font.SysFont("segoeui",12)
        self.F13 = pygame.font.SysFont("segoeui",13)
        self.F14 = pygame.font.SysFont("segoeui",14,bold=True)
        self.F16 = pygame.font.SysFont("segoeui",16,bold=True)
        self.F20 = pygame.font.SysFont("segoeui",20,bold=True)
        self.F26 = pygame.font.SysFont("segoeui",26,bold=True)

        self.start = (ROWS//2, 2)
        self.goal  = (ROWS//2, COLS-3)
        self.grid  = gen_barriers(ROWS,COLS,self.start,self.goal)
        self.vis   = [[0]*COLS for _ in range(ROWS)]   # 0 empty 2 explored 3 path 4 adv_exp

        self.algo  = "bfs"
        self.tool  = "wall"
        self.speed = 2
        self.animating = False
        self.mdown = False
        self.rdown = False
        self.last  = None
        self.all_r = {}
        self.log   = ["Barriers generated. Press RUN or SPACE to start.",
                      "Right-click to erase walls. Try RUN ALL to compare all 6."]
        self.tab   = "stats"
        self._eq=[]; self._aq=[]; self._pq=[]
        self._ph="idle"; self._ai=0; self._lt=0

        self._build()

    # ── Build UI ─────────────────────────────────────────────────────────────
    def _build(self):
        sx  = GRID_W + 10
        sw  = SIDEBAR_W - 20
        PAD = 6   # gap between elements

        y = HEADER_H + 10

        # Section: Algorithms
        self._sb_algo_y = y   # remember for label drawing
        y += 18               # space for section label

        self.abtns = {}
        BTN_H = 34
        for n in ALGO_ORDER:
            inf = ALGO_DATA[n]
            self.abtns[n] = Btn(sx, y, sw, BTN_H, f"[{inf['key']}]  {inf['full']}",
                                bg=inf["light"], fg=inf["color"], fs=12, rad=7,
                                tip=inf["desc"])
            y += BTN_H + PAD

        y += 4
        pygame.draw.line  # divider placeholder

        # Section: Draw tool
        self._sb_tool_y = y
        y += 18
        bw4 = (sw-9)//4
        self.tbtns = {
            "wall" :Btn(sx,           y, bw4, 30, "Wall",  (226,232,240), C_TXT,   fs=12, rad=6, tip="Draw walls [W]"),
            "erase":Btn(sx+bw4+3,     y, bw4, 30, "Erase", L_RED,         C_RED,   fs=12, rad=6, tip="Erase [E]"),
            "start":Btn(sx+bw4*2+6,   y, bw4, 30, "Start", L_GREEN,       C_GREEN, fs=12, rad=6, tip="Move start [S]"),
            "goal" :Btn(sx+bw4*3+9,   y, bw4, 30, "Goal",  L_ORANGE,      C_ORANGE,fs=12, rad=6, tip="Move goal [G]"),
        }
        y += 30 + PAD + 4

        # Section: Actions
        self._sb_action_y = y
        y += 18
        hw = (sw-PAD)//2
        self.run_b  = Btn(sx,       y, hw, 38, "RUN",     C_ACCENT,  WHITE, fs=15, rad=9, icon="▶", tip="Run selected [Space]")
        self.rall_b = Btn(sx+hw+PAD,y, hw, 38, "RUN ALL", C_PURPLE,  WHITE, fs=15, rad=9, icon="⚡",tip="Benchmark all 6 [A]")
        y += 38 + PAD

        hw3 = (sw-PAD*2)//3
        self.maze_b = Btn(sx,           y, hw3, 28, "Maze",     L_PURPLE, C_PURPLE, fs=12, rad=6, tip="Maze [M]")
        self.barr_b = Btn(sx+hw3+PAD,   y, hw3, 28, "Barriers", L_BLUE,   C_ACCENT, fs=12, rad=6, tip="New barriers [B]")
        self.rand_b = Btn(sx+hw3*2+PAD*2,y,hw3, 28, "Random",   L_TEAL,   C_TEAL,   fs=12, rad=6, tip="Random [O]")
        y += 28 + PAD

        self.clr_b  = Btn(sx,       y, hw, 28, "Clear Path", L_RED,        C_RED,   fs=12, rad=6, icon="✕", tip="Clear [C]")
        self.rst_b  = Btn(sx+hw+PAD,y, hw, 28, "Reset Grid", (226,232,240),C_TXT,   fs=12, rad=6, icon="↺", tip="Reset [R]")
        y += 28 + PAD + 6

        # Section: Speed
        self._sb_speed_y = y
        y += 18
        self.sld = Slider(sx+4, y+2, sw-8, 0, 4, self.speed, C_ACCENT)
        y += 28   # slider height + gap
        sbw = (sw-PAD*4)//5
        self.sbtns = []
        for i in range(5):
            self.sbtns.append(Btn(sx+i*(sbw+PAD), y, sbw, 22, str(i+1),
                C_ACCENT if i==self.speed else (226,232,240),
                WHITE    if i==self.speed else C_MUT,
                fs=11, rad=5, tip=SPEED_LABELS[i]))
        y += 22 + 8

        # Legend dots (at bottom of sidebar)
        self._legend_y = y

        # STOP overlay
        self.stop_b = Btn(GRID_W//2-65, HEADER_H+GRID_H//2-22, 130,44,
                          "■  STOP", C_RED, WHITE, fs=16, rad=10, tip="Stop [Space]")

        # Footer tabs
        fy  = HEADER_H + GRID_H + 8
        tw  = (GRID_W - PAD*2) // 3
        self.tabbtns = {
            "stats"  : Btn(PAD,            fy, tw, 30, "📊  Stats",   L_BLUE,   C_ACCENT,  fs=13, rad=7),
            "compare": Btn(PAD+tw+PAD,     fy, tw, 30, "⚡  Compare", L_PURPLE, C_PURPLE,  fs=13, rad=7),
            "help"   : Btn(PAD+tw*2+PAD*2, fy, tw, 30, "❓  Help",    L_TEAL,   C_TEAL,    fs=13, rad=7),
        }

    # ── Draw helpers ─────────────────────────────────────────────────────────
    def _T(self, text, font, color, x, y, anchor="topleft"):
        s = font.render(str(text), True, color)
        r = s.get_rect(**{anchor:(x,y)})
        self.screen.blit(s, r)
        return r

    def _box(self, x,y,w,h, col, rad=6, bc=None, bw=1):
        pygame.draw.rect(self.screen, col, (x,y,w,h), border_radius=rad)
        if bc: pygame.draw.rect(self.screen, bc, (x,y,w,h), bw, border_radius=rad)

    def _pill(self, text, font, bg, fg, cx, cy):
        ts = font.render(text, True, fg)
        tw,th = ts.get_size()
        px,py = 10,4
        self._box(cx-(tw//2+px), cy-(th//2+py), tw+px*2, th+py*2, bg, rad=20, bc=BORDER)
        self.screen.blit(ts, ts.get_rect(center=(cx,cy)))

    def _section(self, text, x, y):
        """Draw a clean section label"""
        s = self.F10.render(text.upper(), True, C_DIM)
        self.screen.blit(s, (x, y))
        return s.get_height()

    def _divider(self, y, x1=None, x2=None):
        x1 = x1 or GRID_W+10; x2 = x2 or GRID_W+SIDEBAR_W-10
        pygame.draw.line(self.screen, BORDER, (x1,y), (x2,y))

    # ── Grid helpers ─────────────────────────────────────────────────────────
    def _cell(self,mx,my):
        if not (0<=mx<GRID_W and HEADER_H<=my<HEADER_H+GRID_H): return None
        r,c = (my-HEADER_H)//CELL, mx//CELL
        return (r,c) if 0<=r<ROWS and 0<=c<COLS else None

    def _apply(self,cell):
        r,c = cell
        if   self.tool=="wall":
            if (r,c)!=self.start and (r,c)!=self.goal: self.grid[r][c]=1
        elif self.tool=="erase": self.grid[r][c]=0; self.vis[r][c]=0
        elif self.tool=="start": self.start=(r,c); self.grid[r][c]=0
        elif self.tool=="goal":  self.goal=(r,c);  self.grid[r][c]=0

    def _erase(self,cell): r,c=cell; self.grid[r][c]=0; self.vis[r][c]=0
    def _clear(self):      self.vis=[[0]*COLS for _ in range(ROWS)]

    def _reset(self):
        self.grid=gen_barriers(ROWS,COLS,self.start,self.goal)
        self._clear(); self.last=None; self.all_r={}
        self.animating=False; self._ph="idle"
        self._log("Grid reset with new barriers.")

    def _log(self,m):
        self.log.append(m)
        if len(self.log)>80: self.log=self.log[-80:]

    def _sync_sp(self):
        for i,b in enumerate(self.sbtns):
            b.bg = C_ACCENT if i==self.speed else (226,232,240)
            b.fg = WHITE    if i==self.speed else C_MUT

    # ── Run ──────────────────────────────────────────────────────────────────
    def _run(self, algo=None):
        if self.animating: return
        algo = algo or self.algo; self._clear()
        r = ALGO_FN[algo](deepcopy(self.grid), self.start, self.goal)
        self.last = r
        self._log(f"[{algo.upper()}]  {r.ms:.2f} ms  |  {r.nodes} nodes  |  "
                  f"path={'N/A' if not r.found else r.pathlen}  |  {r.kb:.1f} KB")
        self._sanim(r)

    def _runall(self):
        if self.animating: return
        self._log("Running all 6 algorithms..."); gc=deepcopy(self.grid); self.all_r={}
        for n in ALGO_ORDER:
            rv=ALGO_FN[n](gc,self.start,self.goal); self.all_r[n]=rv
            self._log(f"  {n.upper():<12}  {rv.ms:.2f}ms  nodes={rv.nodes}  "
                      f"path={'N/A' if not rv.found else rv.pathlen}")
        self._log("Done! ★=best. See Compare tab.")
        self.tab="compare"
        if self.algo in self.all_r:
            self.last=self.all_r[self.algo]; self._sanim(self.last)

    def _sanim(self,r):
        self._clear(); self._eq=r.explored[:]; self._aq=r.adv_exp[:]
        self._pq=r.path[:]; self._ph="explored"; self._ai=0
        self._lt=pygame.time.get_ticks(); self.animating=True

    def _tick(self):
        if not self.animating: return
        delay=SPEED_DELAYS[self.speed]; now=pygame.time.get_ticks()
        if delay==0:
            for r,c in self._eq:
                if (r,c)!=self.start and (r,c)!=self.goal: self.vis[r][c]=2
            for r,c in self._aq:
                if self.vis[r][c]==0: self.vis[r][c]=4
            for r,c in self._pq:
                if (r,c)!=self.start and (r,c)!=self.goal: self.vis[r][c]=3
            self.animating=False; self._ph="idle"; return
        if now-self._lt<delay: return
        self._lt=now
        steps=max(1,4-self.speed) if self.speed<3 else 8
        if self._ph=="explored":
            for _ in range(steps):
                if self._ai>=len(self._eq): self._ph="adv"; self._ai=0; break
                r,c=self._eq[self._ai]
                if (r,c)!=self.start and (r,c)!=self.goal: self.vis[r][c]=2
                self._ai+=1
        elif self._ph=="adv":
            for _ in range(steps):
                if self._ai>=len(self._aq): self._ph="path"; self._ai=0; break
                r,c=self._aq[self._ai]
                if self.vis[r][c]==0: self.vis[r][c]=4
                self._ai+=1
        elif self._ph=="path":
            if self._ai>=len(self._pq): self.animating=False; self._ph="idle"; return
            r,c=self._pq[self._ai]
            if (r,c)!=self.start and (r,c)!=self.goal: self.vis[r][c]=3
            self._ai+=1

    # ── Events ───────────────────────────────────────────────────────────────
    def _events(self):
        mx,my=pygame.mouse.get_pos()
        all_b=[*self.abtns.values(),*self.tbtns.values(),*self.tabbtns.values(),
               self.run_b,self.rall_b,self.maze_b,self.barr_b,self.rand_b,
               self.clr_b,self.rst_b,self.stop_b,*self.sbtns]
        for b in all_b: b.upd((mx,my))

        for ev in pygame.event.get():
            if ev.type==pygame.QUIT: pygame.quit(); sys.exit()
            self.sld.on_event(ev)
            if self.sld.v!=self.speed: self.speed=self.sld.v; self._sync_sp()

            if ev.type==pygame.MOUSEBUTTONDOWN and ev.button==1:
                p=ev.pos
                for n,b in self.abtns.items():
                    if b.hit(p): self.algo=n; self._log(f"Selected: {ALGO_DATA[n]['full']}")
                for t,b in self.tbtns.items():
                    if b.hit(p): self.tool=t
                for t,b in self.tabbtns.items():
                    if b.hit(p): self.tab=t
                for i,b in enumerate(self.sbtns):
                    if b.hit(p): self.speed=i; self.sld.v=i; self._sync_sp()
                if self.run_b.hit(p):
                    if self.animating: self.animating=False; self._ph="idle"
                    else: self._run()
                if self.rall_b.hit(p): self._runall()
                if self.maze_b.hit(p):
                    self.grid=gen_maze(ROWS,COLS,self.start,self.goal)
                    self._clear(); self.all_r={}; self._log("Maze generated.")
                if self.barr_b.hit(p):
                    self.grid=gen_barriers(ROWS,COLS,self.start,self.goal)
                    self._clear(); self.all_r={}; self._log("New barriers generated.")
                if self.rand_b.hit(p):
                    self.grid=gen_random(ROWS,COLS,self.start,self.goal)
                    self._clear(); self.all_r={}; self._log("Random obstacles.")
                if self.clr_b.hit(p):
                    self._clear(); self.animating=False; self._log("Path cleared.")
                if self.rst_b.hit(p): self._reset()
                if self.animating and self.stop_b.hit(p):
                    self.animating=False; self._ph="idle"; self._log("Stopped.")
                if p[0]<GRID_W:
                    cell=self._cell(p[0],p[1])
                    if cell: self.mdown=True; self._apply(cell)

            elif ev.type==pygame.MOUSEBUTTONDOWN and ev.button==3:
                cell=self._cell(ev.pos[0],ev.pos[1])
                if cell: self.rdown=True; self._erase(cell)
            elif ev.type==pygame.MOUSEBUTTONUP:
                if ev.button==1: self.mdown=False
                if ev.button==3: self.rdown=False
            elif ev.type==pygame.MOUSEMOTION:
                if self.mdown and ev.pos[0]<GRID_W:
                    cell=self._cell(ev.pos[0],ev.pos[1])
                    if cell: self._apply(cell)
                if self.rdown:
                    cell=self._cell(ev.pos[0],ev.pos[1])
                    if cell: self._erase(cell)
            elif ev.type==pygame.KEYDOWN:
                km={pygame.K_1:"bfs",pygame.K_2:"dfs",pygame.K_3:"astar",
                    pygame.K_4:"dijkstra",pygame.K_5:"hillclimb",pygame.K_6:"minimax"}
                if ev.key in km: self.algo=km[ev.key]
                elif ev.key==pygame.K_w: self.tool="wall"
                elif ev.key==pygame.K_e: self.tool="erase"
                elif ev.key==pygame.K_s: self.tool="start"
                elif ev.key==pygame.K_g: self.tool="goal"
                elif ev.key in (pygame.K_SPACE,pygame.K_RETURN):
                    if self.animating: self.animating=False; self._ph="idle"
                    else: self._run()
                elif ev.key==pygame.K_a: self._runall()
                elif ev.key==pygame.K_m:
                    self.grid=gen_maze(ROWS,COLS,self.start,self.goal)
                    self._clear(); self._log("Maze generated.")
                elif ev.key==pygame.K_b:
                    self.grid=gen_barriers(ROWS,COLS,self.start,self.goal)
                    self._clear(); self._log("New barriers generated.")
                elif ev.key==pygame.K_o:
                    self.grid=gen_random(ROWS,COLS,self.start,self.goal)
                    self._clear(); self._log("Random obstacles.")
                elif ev.key==pygame.K_c: self._clear(); self.animating=False
                elif ev.key==pygame.K_r: self._reset()
                elif ev.key==pygame.K_RIGHT:
                    self.speed=min(4,self.speed+1); self.sld.v=self.speed; self._sync_sp()
                elif ev.key==pygame.K_LEFT:
                    self.speed=max(0,self.speed-1); self.sld.v=self.speed; self._sync_sp()
                elif ev.key==pygame.K_ESCAPE: pygame.quit(); sys.exit()
                elif ev.key==pygame.K_F11: pygame.display.toggle_fullscreen()

    # ── Draw: Header ─────────────────────────────────────────────────────────
    def _draw_header(self):
        # Background card
        self._box(0,0,WIN_W,HEADER_H, PANEL, rad=0, bc=BORDER)
        pygame.draw.line(self.screen, BORDER, (0,HEADER_H), (WIN_W,HEADER_H))

        # Title — left side, vertically centered
        title_y = HEADER_H//2 - 14
        self._T("AI Algorithm Arena", self.F26, C_TXT, 16, title_y)

        # Active algo subtitle — tight below title with 4px gap
        inf = ALGO_DATA[self.algo]
        sub_y = title_y + 28
        pygame.draw.circle(self.screen, inf["color"], (18, sub_y+7), 5)
        self._T(inf["full"], self.F13, inf["color"], 28, sub_y)

        # Status pill — right of grid, vertically centered
        status_cx = GRID_W - 80
        status_cy = HEADER_H//2
        if self.animating:
            self._pill("⏳  Running…", self.F14, L_YELLOW, C_YELLOW, status_cx, status_cy)
        else:
            self._pill("✓  Ready", self.F14, L_GREEN, C_GREEN, status_cx, status_cy)

        # Tool pill — center of header
        tool_cx = GRID_W//2
        tc_bg  = {"wall":(226,232,240),"erase":L_RED,"start":L_GREEN,"goal":L_ORANGE}
        tc_fg  = {"wall":C_TXT,"erase":C_RED,"start":C_GREEN,"goal":C_ORANGE}
        self._pill(f"✏  {self.tool.upper()}", self.F14,
                   tc_bg.get(self.tool,(226,232,240)),
                   tc_fg.get(self.tool,C_TXT),
                   tool_cx, HEADER_H//2)

        # Sidebar top border
        pygame.draw.line(self.screen, BORDER, (GRID_W,0), (GRID_W,WIN_H))

    # ── Draw: Grid ───────────────────────────────────────────────────────────
    def _draw_grid(self):
        inf  = ALGO_DATA[self.algo]
        lcol = inf["light"]

        for r in range(ROWS):
            for c in range(COLS):
                x=c*CELL; y=HEADER_H+r*CELL
                v=self.vis[r][c]; g=self.grid[r][c]
                if   g==1:  col=WALL_C
                elif v==3:  col=(252,211,77)   # path amber
                elif v==2:  col=lcol
                elif v==4:  col=(254,202,202)
                else:       col=EMPTY_C
                pygame.draw.rect(self.screen,col,(x,y,CELL,CELL))
                pygame.draw.rect(self.screen,GRID_L,(x,y,CELL,CELL),1)

        # Walls with bevel
        for r in range(ROWS):
            for c in range(COLS):
                if self.grid[r][c]==1:
                    x=c*CELL; y=HEADER_H+r*CELL
                    pygame.draw.rect(self.screen,WALL_C,(x,y,CELL,CELL))
                    pygame.draw.line(self.screen,(75,90,115),(x,y),(x+CELL-1,y))
                    pygame.draw.line(self.screen,(75,90,115),(x,y),(x,y+CELL-1))
                    pygame.draw.line(self.screen,(25,32,45),(x+CELL-1,y),(x+CELL-1,y+CELL-1))
                    pygame.draw.line(self.screen,(25,32,45),(x,y+CELL-1),(x+CELL-1,y+CELL-1))

        # Path dots
        for r in range(ROWS):
            for c in range(COLS):
                if self.vis[r][c]==3 and (r,c)!=self.start and (r,c)!=self.goal:
                    pygame.draw.circle(self.screen,(160,105,0),
                                       (c*CELL+CELL//2,HEADER_H+r*CELL+CELL//2),3)

        # Start / Goal with shadow
        def mark(pos,col,letter):
            r,c=pos; x=c*CELL; y=HEADER_H+r*CELL
            pygame.draw.rect(self.screen,SHADOW,(x+3,y+3,CELL-2,CELL-2),border_radius=5)
            pygame.draw.rect(self.screen,col,(x+1,y+1,CELL-2,CELL-2),border_radius=5)
            s=self.F14.render(letter,True,WHITE)
            self.screen.blit(s,s.get_rect(center=(x+CELL//2,y+CELL//2)))
        mark(self.start, C_GREEN,  "S")
        mark(self.goal,  C_ORANGE, "G")


    # ── Draw: Sidebar ─────────────────────────────────────────────────────────
    def _draw_sidebar(self):
        sx=GRID_W; sw=SIDEBAR_W
        self._box(sx,0,sw,WIN_H, PANEL, rad=0)
        pygame.draw.line(self.screen,BORDER,(sx,0),(sx,WIN_H))

        # ── Section: Algorithms ──────────────────────────────
        self._section("Algorithms  (1–6 or click)", sx+10, self._sb_algo_y)
        for n,b in self.abtns.items():
            inf=ALGO_DATA[n]; b.active=(n==self.algo)
            b.bg = inf["color"] if b.active else inf["light"]
            b.fg = WHITE        if b.active else inf["color"]
            b.draw(self.screen)
            # optimal indicator dot (right edge)
            dc=C_GREEN if inf["optimal"] else C_RED
            pygame.draw.circle(self.screen,dc,(b.rect.right-10,b.rect.centery),5)
            pygame.draw.circle(self.screen,WHITE,(b.rect.right-10,b.rect.centery),2)

        # ── Divider ──────────────────────────────────────────
        self._divider(self._sb_tool_y-6)

        # ── Section: Draw tool ───────────────────────────────
        self._section("Draw Tool  (W/E/S/G or click)", sx+10, self._sb_tool_y)
        for t,b in self.tbtns.items():
            b.active=(t==self.tool)
            if b.active:
                b.bg={"wall":BORDER2,"erase":C_RED,"start":C_GREEN,"goal":C_ORANGE}[t]
                b.fg=WHITE
            else:
                b.bg={"wall":(226,232,240),"erase":L_RED,"start":L_GREEN,"goal":L_ORANGE}[t]
                b.fg={"wall":C_TXT,"erase":C_RED,"start":C_GREEN,"goal":C_ORANGE}[t]
            b.draw(self.screen)

        # ── Divider ──────────────────────────────────────────
        self._divider(self._sb_action_y-6)

        # ── Section: Actions ─────────────────────────────────
        self._section("Actions", sx+10, self._sb_action_y)
        for b in [self.run_b,self.rall_b,self.maze_b,self.barr_b,
                  self.rand_b,self.clr_b,self.rst_b]:
            b.draw(self.screen)

        # ── Divider ──────────────────────────────────────────
        self._divider(self._sb_speed_y-6)

        # ── Section: Speed ───────────────────────────────────
        self._section(f"Visualization Speed  —  {SPEED_LABELS[self.speed]}  (← →)",
                      sx+10, self._sb_speed_y)
        self.sld.draw(self.screen)
        for b in self.sbtns: b.draw(self.screen)

        # ── Divider & legend ─────────────────────────────────
        ly = self._legend_y
        self._divider(ly)
        ly += 8
        pygame.draw.circle(self.screen,C_GREEN,(sx+14,ly+6),5)
        pygame.draw.circle(self.screen,WHITE,  (sx+14,ly+6),2)
        self._T("Optimal algorithm", self.F10, C_DIM, sx+22, ly)
        ly += 18
        pygame.draw.circle(self.screen,C_RED,  (sx+14,ly+6),5)
        pygame.draw.circle(self.screen,WHITE,  (sx+14,ly+6),2)
        self._T("Not guaranteed optimal", self.F10, C_DIM, sx+22, ly)

    # ── Draw: Footer ─────────────────────────────────────────────────────────
    def _draw_footer(self):
        fy=HEADER_H+GRID_H; fw=GRID_W
        self._box(0,fy,WIN_W,FOOTER_H, PANEL, rad=0)
        pygame.draw.line(self.screen,BORDER,(0,fy),(WIN_W,fy))

        # Tabs
        for t,b in self.tabbtns.items():
            b.active=(t==self.tab)
            b.bg={"stats":L_BLUE,"compare":L_PURPLE,"help":L_TEAL}[t] if b.active else (240,242,248)
            b.fg={"stats":C_ACCENT,"compare":C_PURPLE,"help":C_TEAL}[t] if b.active else C_MUT
            b.draw(self.screen)

        # Tab content starts below tabs with generous padding
        CONTENT_Y = fy + 46

        # ── LOG panel (always visible, right column) ──────────
        LOG_X = fw - 320
        LOG_W = 312
        LOG_Y = CONTENT_Y

        self._box(LOG_X-4, LOG_Y-4, LOG_W+8, FOOTER_H-50, PANEL_ALT, rad=8, bc=BORDER)
        self._T("Log", self.F12, C_DIM, LOG_X+4, LOG_Y)
        max_lines = (FOOTER_H-70) // 16
        log_slice = self.log[-max_lines:]
        for i,line in enumerate(log_slice):
            # newest line is brightest
            alpha = i/len(log_slice) if log_slice else 1
            r2 = int(C_DIM[0]+(C_MUT[0]-C_DIM[0])*alpha)
            g2 = int(C_DIM[1]+(C_MUT[1]-C_DIM[1])*alpha)
            b2 = int(C_DIM[2]+(C_MUT[2]-C_DIM[2])*alpha)
            col = (r2,g2,b2) if i<len(log_slice)-1 else C_TXT
            self._T(line, self.F12, col, LOG_X+4, LOG_Y+16+i*15)

        # ── Tab content (left portion) ────────────────────────
        PANEL_W = fw - 336   # leave gap before log
        if   self.tab=="stats":   self._stats(CONTENT_Y, PANEL_W)
        elif self.tab=="compare": self._compare(CONTENT_Y, PANEL_W)
        else:                     self._help(CONTENT_Y, PANEL_W)

    # ── Footer: Stats tab ─────────────────────────────────────────────────────
    def _stats(self, y, max_w):
        r = self.last
        if not r:
            self._T("No run yet — press  ▶ RUN  or  SPACE",
                    self.F14, C_DIM, 14, y+30)
            return

        inf = ALGO_DATA.get(r.algo,{}); col=inf.get("color",C_TXT)

        # Algorithm name header
        self._T(inf.get("full",r.algo), self.F20, col, 14, y)

        # Stat cards row — below header with clear gap
        cards = [
            ("Exec Time",  f"{r.ms:.3f} ms",                C_CYAN),
            ("Nodes Exp.", f"{r.nodes:,}",                   C_ACCENT),
            ("Path Length",str(r.pathlen) if r.found else "N/A", C_YELLOW if r.found else C_RED),
            ("Memory",     f"{r.kb:.1f} KB",                 C_TEAL),
            ("Found",      "YES  ✓" if r.found else "NO  ✗", C_GREEN if r.found else C_RED),
            ("Optimal",    "Yes  ✓" if inf.get("optimal") else "No  ✗",  C_GREEN if inf.get("optimal") else C_ORANGE),
            ("Complete",   "Yes  ✓" if inf.get("complete") else "No  ✗", C_GREEN if inf.get("complete") else C_ORANGE),
        ]
        n_cards   = len(cards)
        card_h    = 54
        card_gap  = 6
        card_w    = min(105, (max_w - 14 - card_gap*(n_cards-1)) // n_cards)
        cards_y   = y + 28   # clear gap below title

        for i,(lbl,val,vc) in enumerate(cards):
            bx = 14 + i*(card_w+card_gap)
            self._box(bx, cards_y, card_w, card_h, PANEL_ALT, rad=8, bc=BORDER)
            # label on top, value below — with fixed pixel offsets
            self._T(lbl, self.F10, C_DIM, bx+8, cards_y+7)
            self._T(val, self.F14, vc,    bx+8, cards_y+24)

        # Description — below cards with gap
        desc_y = cards_y + card_h + 10
        self._T(inf.get("desc",""), self.F12, C_MUT, 14, desc_y)

    # ── Footer: Compare tab ───────────────────────────────────────────────────
    def _compare(self, y, max_w):
        if not self.all_r:
            self._T("Click  ⚡ RUN ALL  to benchmark all 6 algorithms simultaneously",
                    self.F14, C_DIM, 14, y+30)
            return

        found=[rv for rv in self.all_r.values() if rv.found]
        bt=min(found,key=lambda rv:rv.ms,default=None)
        bn=min(self.all_r.values(),key=lambda rv:rv.nodes)
        bp=min(found,key=lambda rv:rv.pathlen,default=None)
        bm=min(self.all_r.values(),key=lambda rv:rv.kb)

        # Column layout
        COLS_TBL = ["Algorithm","Time (ms)","Nodes","Path","Mem KB","Optimal","Done"]
        CX       = [10,145,215,268,318,364,408]
        ROW_H    = 18

        # Header row
        hdr_y = y
        for h,cx in zip(COLS_TBL,CX):
            self._T(h, self.F10, C_DIM, cx, hdr_y)

        # Separator
        sep_y = hdr_y + 14
        pygame.draw.line(self.screen, BORDER, (8,sep_y), (max_w,sep_y))

        ry = sep_y + 4
        for n in ALGO_ORDER:
            if n not in self.all_r: continue
            rv=self.all_r[n]; inf=ALGO_DATA[n]; c=inf["color"]
            ibt=bt and bt.algo==n
            ibn=bn.algo==n
            ibp=bp and bp.algo==n and rv.found
            ibm=bm.algo==n

            # Highlight active algo row
            if n==self.algo:
                self._box(6,ry-1,max_w-8,ROW_H+1,inf["light"],rad=4)

            vals=[
                (f"●  {inf['label']}", c),
                (f"{rv.ms:.2f}"   +(" ★" if ibt else ""), C_GREEN if ibt else C_TXT),
                (str(rv.nodes)    +(" ★" if ibn else ""), C_GREEN if ibn else C_TXT),
                ((str(rv.pathlen) +(" ★" if ibp else "") if rv.found else "—"),
                 C_GREEN if ibp else (C_TXT if rv.found else C_RED)),
                (f"{rv.kb:.1f}"   +(" ★" if ibm else ""), C_GREEN if ibm else C_TXT),
                ("Yes" if inf["optimal"]  else "No", C_GREEN if inf["optimal"]  else C_RED),
                ("✓"  if rv.found else "✗",           C_GREEN if rv.found else C_RED),
            ]
            for (v,vc),cx in zip(vals,CX):
                self._T(v, self.F12, vc, cx, ry)
            ry += ROW_H

        # Legend below table
        lgd_y = ry + 6
        self._T("★ = best in category  |  highlighted row = currently selected algorithm",
                self.F10, C_DIM, 10, lgd_y)

    # ── Footer: Help tab ──────────────────────────────────────────────────────
    def _help(self, y, max_w):
        keys=[
            ("1 – 6",    "Select algorithm"),
            ("Space / ↵","Run selected algorithm"),
            ("A",        "Run ALL 6 & compare"),
            ("M",        "Generate maze"),
            ("B",        "New barrier layout"),
            ("O",        "Random obstacles"),
            ("C",        "Clear path"),
            ("R",        "Reset grid"),
            ("W",        "Wall draw tool"),
            ("E",        "Erase tool"),
            ("S",        "Move start marker"),
            ("G",        "Move goal marker"),
            ("← →",      "Adjust animation speed"),
            ("F11",      "Toggle fullscreen"),
            ("ESC",      "Quit"),
        ]
        COL_W  = 240
        ROW_H  = 18
        half   = (len(keys)+1)//2

        for i,(k,d) in enumerate(keys):
            col_off = 0 if i<half else COL_W
            ky      = y + (i%half)*ROW_H
            # key badge
            self._box(10+col_off, ky, 72, 15, L_BLUE, rad=4, bc=BORDER)
            self._T(k,  self.F10, C_ACCENT, 13+col_off, ky+1)
            # description
            self._T(d,  self.F12, C_MUT,    88+col_off, ky)

        tip_y = y + half*ROW_H + 8
        self._T("Left-click drag = draw walls  │  Right-click drag = erase walls  │  All sidebar buttons are clickable",
                self.F10, C_DIM, 10, tip_y)

    # ── Main loop ─────────────────────────────────────────────────────────────
    def run(self):
        while True:
            self.clock.tick(FPS)
            self._tick()
            self._events()
            self.screen.fill(BG)
            self._draw_grid()
            self._draw_header()
            self._draw_sidebar()
            self._draw_footer()
            pygame.display.flip()

if __name__=="__main__":
    Game().run()
