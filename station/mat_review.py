"""Read-only viewer for the saved top-camera frames of a SO-101 evaluation."""
from pathlib import Path
import json
import tkinter as tk
from tkinter import ttk

import av
from mat_panel import MatPanel
from so101_station_view import CameraPane, FONT, INK, MUTED, PAPER, set_theme

ROOT=Path(__file__).resolve().parent / "rollouts"
TOP = "observation.images.top"
LABELS = {"success":"成功", "failure":"失败", "unrated":"待评分", "interrupted":"已中断"}


def latest():
    for record in sorted(ROOT.glob("rollout_*/sr.json"),reverse=True):
        report=json.loads(record.read_text(encoding="utf-8"))
        if "camera_indices" not in report["service"]:
            continue
        trials=[t for t in report["trials"] if t.get("episode_index") is not None and t.get("frames")]
        if trials:
            return record.parent, report, trials
    raise ValueError("暂无已保存且核验过相机的测试记录")


def first_frame(folder,trials,number):
    ep=trials[number]["episode_index"]
    base=folder/"videos"/TOP
    meta=folder/"meta"/"episodes"
    row=None
    if meta.exists() and any(meta.rglob("*.parquet")):
        import pyarrow.parquet as pq
        key="videos/"+TOP+"/"
        cols=["episode_index",key+"chunk_index",key+"file_index",key+"from_timestamp"]
        try:
            rows=pq.read_table(meta,columns=cols).to_pylist()
            row=next((r for r in rows if r["episode_index"]==ep),None)
        except (ValueError,OSError):
            # The episode table can exist while its Parquet footer is still pending.
            row=None
    if row is not None:
        path=base/("chunk-%03d"%row[key+"chunk_index"])/("file-%03d.mp4"%row[key+"file_index"])
        start=float(row[key+"from_timestamp"])
    else:
        # LeRobot appends to one file during the station's short batches. Only
        # use frame counts if the episode metadata has not been committed yet.
        files=list(base.glob("*/*.mp4"))
        if len(files)!=1 or any(i!=t["episode_index"] for i,t in enumerate(trials)):
            raise ValueError("录像还在写入，稍后再刷新")
        path=files[0]
        fps=json.loads((folder/"meta/info.json").read_text(encoding="utf-8"))["fps"]
        start=sum(t["frames"] for t in trials[:ep])/fps
    with av.open(str(path)) as cap:
        video=cap.streams.video[0]
        cap.seek(round(start/video.time_base),stream=video,backward=True)
        frame=next(f for f in cap.decode(video) if f.time>=start-.01)
        if abs(frame.time-start)>.04:
            raise ValueError("首帧时间未对齐，请稍后刷新")
        return frame.to_ndarray(format="rgb24")


class Review:
    def __init__(self,root):
        self.root=root
        root.title("SO-101 | 垫板对照 · 已保存的测试")
        root.geometry("966x720")
        root.minsize(710,485)
        root.configure(bg=PAPER,padx=18,pady=14)
        set_theme(root)
        header=tk.Frame(root,bg=PAPER)
        header.pack(fill="x",pady=(0,9))
        tk.Label(header,text="垫板对照",font=(FONT,16,"bold"),fg=INK,bg=PAPER).pack(side="left")
        ttk.Button(header,text="刷新记录",command=self.refresh).pack(side="right")
        self.selector=ttk.Combobox(header,width=19,state="readonly",font=(FONT,10))
        self.selector.pack(side="right",padx=9)
        self.selector.bind("<<ComboboxSelected>>",self.show)
        self.summary=tk.Label(header,font=(FONT,10),fg=MUTED,bg=PAPER)
        self.summary.pack(side="left",padx=12)
        self.view=CameraPane(root,"顶部相机 · 本轮起始帧","—")
        self.view.pack(fill="both",expand=True)
        self.panel=MatPanel(root,self.view)
        self.panel.pack(fill="x",pady=(9,6))
        self.note=tk.Label(root,anchor="w",text="",bg=PAPER,fg=MUTED,font=(FONT,9))
        self.note.pack(fill="x")
        self.refresh()

    def refresh(self):
        try:
            self.folder,report,self.trials=latest()
            self.view.index=report["service"]["camera_indices"]["top"]
            self.summary.configure(text=f'本批已评分 {report["scored"]} 轮 · 成功 {report["successes"]} 轮')
            self.selector.configure(values=[f'第 {t["trial"]} 轮　{LABELS.get(t["outcome"],"已保存")}'
                                            for t in self.trials])
            self.selector.current(len(self.trials)-1)
            self.show()
        except Exception as e:
            self.note.configure(text=str(e)[:85])

    def show(self,*_):
        try:
            self.view.display("waiting")
            index=self.selector.current()
            img=first_frame(self.folder,self.trials,index)
            self.view.display("review",img)
            time=self.trials[index]["started_at"][:19].replace("T"," ")
            self.note.configure(text=f"{time}　·　已保存的画面　·　偏移按 415 × 295 mm 垫板估算。仅供对照。")
        except Exception as e:
            self.view.display("offline")
            self.note.configure(text="无法读取本轮起始帧，请稍后刷新。"+str(e)[:52])


if __name__=="__main__":
    window=tk.Tk()
    app=Review(window)
    window.mainloop()
