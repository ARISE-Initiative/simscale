from author import *
contract="""Output ONLY raw Python module mug.py, no markdown. Public API build(seed:int) returns (body,handle,params), two closed outward-oriented watertight trimesh.Trimesh solids in meters and JSON metadata dict incl family. Z up bottom z=0, centered at x=y=0 with handle at +X, peg along Y. Use numpy, math, random, trimesh, optional manifold3d only. No I/O, no subprocess or external files. Deterministic varied samples for arbitrary seeds. Decide all geometry and dependencies yourself. Preserve functional open cavity and handle, robust connection, ordinary real scale. We evaluate peg passage (6mm radius plus 1mm margin), parallel jaw width <=105mm, mesh validity and morphology, MuJoCo stability. Explain design rationale in module docstring. Fit a complete implementation in 2300 tokens."""
if __name__=='__main__':
    dest=Path(sys.argv[1])
    dest.mkdir()
    prompt=task+contract+'\nYour visual analysis and coverage plan:\n'+Path('plan.txt').read_text(encoding='utf8')
    imgs=[]
    if len(sys.argv)>2:
        prev=Path(sys.argv[2])
        prompt+='\nYour previous generator:\n'+(prev/'mug.py').read_text(encoding='utf8')+'\nIndependent measurements:\n'+(prev/'feedback.json').read_text(encoding='utf8')
        if (prev/'sheet.jpg').exists(): imgs.append(prev/'sheet.jpg')
        prompt+='\nLast image is your own render grid if provided. Critique against references. Revise your ACTUAL geometry algorithm in source to address failures and missing real shapes, retain diversity. State observed evidence and changes in docstring. No cherry-picking seeds or modifying tests.'
    (dest/'prompt.txt').write_text(prompt,encoding='utf8')
    result=agent(prompt,dest/'output.txt',imgs)
    code=re.search(r'```(?:python)?\s*([\s\S]+?)```',result)
    source=(code.group(1) if code else result).strip()+'\n'
    (dest/'mug.py').write_text(source,encoding='utf8')
    compile(source,'mug.py','exec')
