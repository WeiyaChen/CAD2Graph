"""Optional RDFLib 7.1.4 readback. Each drawing has its own graph and ID scope."""
import argparse
import sys
from collections import Counter
from build import OUT, SOURCES, Path, read, save

sys.path.append('output/v3/bench/whole_floor_kg_check_20261222/deps')
import rdflib
from rdflib import Graph, Namespace, RDF


def check(out):
    counts = Counter()
    sizes = {}
    for n in sorted(SOURCES):
        f = out/'graphs'/(n+'.jsonld')
        source = read(f)
        rdf = Graph().parse(data=f.read_text('utf8'),format='json-ld')
        ctx = source['@context']
        bot,props,inst,geo = [Namespace(ctx[k]) for k in ('bot','props','inst','geo')]
        for typ in ('Space','Element','Zone'):
            subjects = {inst[x['@id'][5:]] for x in source['@graph'] if 'bot:'+typ in x['@type']}
            assert subjects==set(rdf.subjects(RDF.type,bot[typ])),(n,typ)
            counts[typ]+=len(subjects)
        for rel in ('adjacentZone','containsElement','interfaceOf','hasSpace'):
            refs = {(inst[x['@id'][5:]],inst[z['@id'][5:]]) for x in source['@graph'] for z in x.get('bot:'+rel,[])}
            assert refs==set(rdf.subject_objects(bot[rel])),(n,rel)
            counts[rel]+=len(refs)
        for x in source['@graph']:
            uid = inst[x['@id'][5:]]
            if 'geo:asWKT' in x:
                assert rdf.value(uid,geo.asWKT) is not None
            expected = sorted((v['raw_text'],v['std_label'],v['coordinates']) for v in x.get('props:textAnchors',[]))
            actual = sorted((str(rdf.value(a,props.rawText)),str(rdf.value(a,props.standardLabel)),
                             [u.toPython() for u in rdf.items(rdf.value(a,props.coordinates))])
                            for a in rdf.objects(uid,props.textAnchors))
            assert actual==expected,(n,uid)
            counts['anchors']+=len(actual)
        sizes[n] = len(rdf)
    summary = dict(rdflib=rdflib.__version__,drawings=len(sizes),triples=sum(sizes.values()),counts=dict(counts))
    print(summary)
    save(out/'rdf_validation.json',dict(summary=summary,per_drawing=sizes))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    check(parser.parse_args().output)
