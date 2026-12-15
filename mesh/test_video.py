"""Exercise video dispatch and the real JS motion kernel without rendering frames."""

import io
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from . import __main__ as mesh
from . import video


class VideoTests(unittest.TestCase):
    def folder(self, name):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / name
        path.mkdir()
        for source in ("plan.json", "pattern.ru.md", "formed.glb"):
            (path / source).touch()
        return path.resolve()

    def test_motion_is_shared_and_cache_lasts_until_last_page(self):
        first, second = self.folder("Хомяк"), self.folder("red panda")
        captured = []

        def run(argv, *, env, check):
            node, script, mode, folder, cache = argv
            self.assertEqual(node, "node")
            self.assertTrue(Path(script).is_file())
            self.assertTrue(check)
            self.assertEqual(env["YARNIFY_BROWSER"], "chrome")
            self.assertEqual(
                env["NODE_PATH"].split(os.pathsep),
                [
                    str(Path.cwd() / "node_modules"),
                    str(Path.cwd().parent / "node_modules"),
                    "external",
                ],
            )
            stamp = Path(cache) / "motion.json"
            if mode == "motion":
                stamp.touch()
            self.assertTrue(stamp.is_file())
            captured.append((mode, Path(folder), cache))

        with (
            patch.dict(os.environ, NODE_PATH="external", YARNIFY_BROWSER=""),
            patch.object(video.subprocess, "run", run),
        ):
            paths = video.render([first, second, first])
        self.assertEqual(paths, [first / "lesson.mp4", second / "lesson.mp4"])
        cache = captured[0][2]
        self.assertEqual(
            captured,
            [
                ("motion", first, cache),
                ("pages", first, cache),
                ("pages", second, cache),
            ],
        )
        self.assertFalse(Path(cache).exists())

    def test_preflight_checks_all_inputs_before_starting_browser(self):
        one, two = self.folder("a"), self.folder("b")
        (two / "formed.glb").unlink()
        with (
            patch.object(video.subprocess, "run") as run,
            self.assertRaisesRegex(ValueError, "formed.glb"),
        ):
            video.render([one, two])
        run.assert_not_called()

    def test_failure_stops_render_and_respects_channel(self):
        folder = self.folder("panda")
        with (
            patch.dict(os.environ, YARNIFY_BROWSER="msedge"),
            patch.object(
                video.subprocess,
                "run",
                side_effect=subprocess.CalledProcessError(7, "node"),
            ) as run,
            self.assertRaisesRegex(OSError, "motion.*exit 7"),
        ):
            video.render([folder])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs["env"]["YARNIFY_BROWSER"], "msedge")

    def test_video_requires_points_or_verify(self):
        err = io.StringIO()
        with (
            patch.object(mesh, "generate") as build,
            redirect_stderr(err),
            self.assertRaises(SystemExit),
        ):
            mesh.main(["job.json", "out", "--video"])
        self.assertIn("--verify", err.getvalue())
        self.assertIn("--points", err.getvalue())
        build.assert_not_called()

    def test_render_runs_after_model_build(self):
        dest = self.folder("Хомяк")
        (dest / "full.yarnify.txt").write_text("test", encoding="utf8")
        for option in [["--points", str(dest / "check.pts.json")], ["--verify"]]:
            with (
                self.subTest(option=option),
                redirect_stdout(io.StringIO()),
                patch.object(mesh, "generate", return_value={"pieces": []}),
                patch.object(mesh, "validate", return_value=0),
                patch("amikit.mesh.verify.check") as check,
                patch("amikit.mesh.model.generate") as make,
                patch(
                    "amikit.mesh.silhouette.compare",
                    return_value={"front_iou": 1, "side_iou": 1},
                ),
                patch.object(video, "render") as render,
            ):
                mesh.main(["job.json", str(dest), "--video", *option])
                check.assert_called_once()
                self.assertEqual(make.call_count, 2)
                render.assert_called_once_with([dest])

    def test_standalone_cli_dispatch(self):
        with patch.object(video, "render", return_value=[]) as render:
            self.assertEqual(video.main(["a", "b"]), 0)
        render.assert_called_once_with([Path("a"), Path("b")])

    @unittest.skipUnless(
        shutil.which("node"), "Node is required for the lesson motion tests"
    )
    def test_motion(self):
        env = video._environment()
        available = subprocess.run(
            ["node", "-e", "require.resolve('esbuild');require.resolve('three')"],
            check=False,
            capture_output=True,
            env=env,
        )
        if available.returncode:
            self.skipTest(
                "Add esbuild and three to NODE_PATH to test the lesson motion kernel"
            )
        result = subprocess.run(
            ["node", "-e", _BUNDLE, str(video._RUNNER.parent)],
            check=False,
            input=_CHECKS,
            text=True,
            capture_output=True,
            env=env,
            timeout=45,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-1800:])


_BUNDLE = """
const path=require("node:path")
const code=require("esbuild").buildSync({
  bundle:true,write:false,platform:"node",
  stdin:{contents:require("node:fs").readFileSync(0,"utf8"),resolveDir:process.argv[1]},
  nodePaths:process.env.NODE_PATH.split(path.delimiter),
}).outputFiles[0].text
new Function("require", code)(require)
"""

_CHECKS = """
import { work, material } from './motion.js'
import { yarnSolver } from './solver.js'
import {Vector3 as V,CatmullRomCurve3} from 'three'
import assert from 'node:assert/strict'

const direct = [new V(),new V(3,0,0),new V(3,4,0)]
const {points,reserve}=material(direct,10,10)
assert.equal(reserve,3)
assert.deepEqual(points[3].toArray(),[3,0,0])
assert.deepEqual(points[10].toArray(),[3,7,0])
assert.equal(direct.length,3)
assert.throws(()=>material(direct,6,10),/yarn/i)
assert.equal(material(direct,7,14).reserve,0)
for(const kind of ['ring','sc','inc','dec','chain']){
  const length=kind==='ring'?150:kind==='chain'?100:540
  const steps=Math.round(length/.075)
  const initial=work(kind,0)
  for(const t of [0,.1,.23,.32,.49,.56,.72,.82,.94,1]){
    const state=work(kind,t)
    assert.deepEqual(state,work(kind,t),'paused contacts must not drift')
    assert.equal(state.g.length,initial.g.length)
    assert.ok(Math.abs(state.axis.length()-1)<1e-7)
    assert.deepEqual(state.pinch,initial.pinch)
    const guide=state.g.filter((v,i,g)=>!i||v.distanceTo(g[i-1])>1e-5)
    const smooth=new CatmullRomCurve3(guide,false,'centripetal').getPoints((guide.length-1)*6)
    const {points,reserve}=material(smooth,length,steps)
    assert.equal(points.length,steps+1)
    assert.ok(reserve>=0)
    const used=smooth.slice(1).reduce((s,p,i)=>s+p.distanceTo(smooth[i]),0)
    assert.ok(Math.abs(used+reserve-length)<1e-6)
    assert.ok(points[0].distanceTo(guide[0])<1e-7)
    for(let i=1;i<points.length;i++){
      assert.ok(points[i].distanceTo(points[i-1])<=length/steps+1e-6)
    }
  }
}
// Runtime solver. Check every delivered frame, including the exact
// stationary interval between bringing up the loop and the next yarn over.
for(const [kind,seconds] of Object.entries({sc:18,chain:9,inc:14,dec:16,ring:10})){
  const sim=yarnSolver(kind,seconds)
  const start=sim.sample(0)
  const fixed=start.points.slice(0,start.firstLive).map(v=>v.clone())
  let prev=start.points.slice(start.firstLive).map(v=>v.clone())
  const count=seconds*25
  for(let frame=1;frame<=count;frame++){
    const current=sim.sample(frame/count)
    const {points,firstLive,reserve,pitch}=current
    assert.equal(points.length,start.points.length)
    assert.ok(reserve>=0)
    assert.ok(points.slice(0,firstLive).every((p,i)=>p.equals(fixed[i])))
    for(let i=firstLive;i<points.length;i++){
      const p=points[i],last=prev[i-firstLive]
      assert.ok(p.distanceTo(last)<=.176001,'material velocity jump')
      if(i>firstLive)assert.ok(Math.abs(p.distanceTo(points[i-1])-pitch)<1e-8,'unpaid yarn')
      if(frame===1 || frame===count) assert.ok(last.equals(p),'drift during rest')
      last.copy(p)
    }
  }
  assert.ok(sim.sample(1).points.slice(start.firstLive).every((p,i)=>p.equals(prev[i])))
  const midpoint=sim.sample(.5).points.slice(start.firstLive).map(v=>v.clone())
  const independent=yarnSolver(kind,seconds).sample(.5)
  assert.ok(independent.points.slice(start.firstLive).every((p,i)=>p.equals(midpoint[i])))
  if(kind==='sc'){
    const held=sim.sample(.52).points.slice(start.firstLive).map(v=>v.clone())
    assert.ok(sim.sample(.555).points.slice(start.firstLive).every((p,i)=>p.equals(held[i])))
  }
}
assert.ok(work('ring',1).grip.x>work('ring',0).grip.x)
assert.ok(work('inc',0).g.length>work('sc',0).g.length)
assert.ok(work('dec',.23).tip.x<work('sc',.23).tip.x)
"""
