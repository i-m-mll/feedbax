import { relative, resolve } from 'node:path';
import ts from 'typescript';

// Browser specs make files only from registered seeds and read a project's stored members only through
// `e2e/studio/fixtures/stored.ts`, so a change of stored form fails here or in the seed gate rather than in a browser.

const web = resolve(import.meta.dir, '..');
const studio = resolve(web, 'e2e/studio') + '/';
const stored = resolve(studio, 'fixtures/stored.ts');
const seeds = resolve(studio, 'fixtures/seeds') + '/';
const registry = resolve(seeds, 'registry.ts');

const config = ts.getParsedCommandLineOfConfigFile(resolve(web, 'tsconfig.e2e.json'), {}, {
  ...ts.sys, onUnRecoverableConfigFileDiagnostic: (diagnostic) => { throw new Error(ts.flattenDiagnosticMessageText(diagnostic.messageText, '\n')); },
})!;
const specs = config.fileNames.filter((path) => path.startsWith(studio));
const program = ts.createProgram(specs, { ...config.options, noEmit: true, composite: false, incremental: false });
const checker = program.getTypeChecker();

const errors: string[] = [];

const storedProject = (node: ts.Node) => checker.getTypeAtLocation(node).aliasSymbol?.name === 'Project';
const callee = (node: ts.CallExpression) => ts.isIdentifier(node.expression) ? node.expression.text
  : ts.isPropertyAccessExpression(node.expression) ? node.expression.name.text : undefined;
const contains = (node: ts.Node, found: (node: ts.Node) => boolean): boolean => found(node) || !!ts.forEachChild(node, (child) => contains(child, found) || undefined);

/** A path into a project folder's stored files. */
const storedPath = (node: ts.Node) => ts.isStringLiteralLike(node) && /^(documents|steps)$|\.feedbax$|^presentation\.json$|\/(documents|steps)\//.test(node.text)
  || ts.isTemplateSpan(node) && /\/(documents|steps)\//.test(node.literal.text);

function readsFile(node: ts.Node) {
  if (!ts.isCallExpression(node)) return false;
  const name = callee(node);
  if (name === 'readFile' || name === 'readFileSync') return contains(node.arguments[0]!, storedPath);
  if (name !== 'runProjectFixture') return false;
  const action = node.arguments[1];
  return action === undefined || ts.isStringLiteralLike(action) && /(^|-)files$/.test(action.text);
}

function check(source: ts.SourceFile) {
  const path = source.fileName;
  const report = (node: ts.Node, message: string) => {
    const line = source.getLineAndCharacterOfPosition(node.getStart(source)).line + 1;
    errors.push(`${relative(web, path)}:${line} ${message}`);
  };
  const readsStored = path !== stored;
  const visit = (node: ts.Node) => {
    if (ts.isAsExpression(node) && ts.isAsExpression(node.expression) && node.expression.type.kind === ts.SyntaxKind.UnknownKeyword) {
      report(node, '`as unknown as`; give the value its type where it enters');
    }
    if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression) && ts.isIdentifier(node.expression.expression) &&
      node.expression.expression.text === 'JSON' && node.expression.name.text === 'parse' &&
      node.arguments.some((argument) => contains(argument, readsFile))) {
      report(node, 'JSON.parse of a stored file; seed with pythonSeeds or a registered seed, and read through fixtures/stored.ts');
    }
    if (readsStored && (ts.isPropertyAccessExpression(node) || ts.isElementAccessExpression(node)) && storedProject(node.expression)) {
      report(node, "a stored project's member; read it through fixtures/stored.ts");
    }
    if (readsStored && ts.isObjectBindingPattern(node) && storedProject(node)) {
      report(node, "a stored project's member; read it through fixtures/stored.ts");
    }
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === 'seed' && path !== registry &&
      !(path.startsWith(seeds) && isModuleScope(node))) {
      report(node, 'a seed is registered at module scope in fixtures/seeds/*.ts');
    }
    ts.forEachChild(node, visit);
  };
  visit(source);
}

function isModuleScope(node: ts.Node) {
  for (let parent = node.parent; !ts.isSourceFile(parent); parent = parent.parent) {
    if (ts.isFunctionLike(parent)) return false;
  }
  return true;
}

for (const source of program.getSourceFiles()) {
  if (source.fileName.startsWith(studio)) check(source);
}

if (errors.length) {
  console.error(errors.join('\n'));
  console.error(`\n${errors.length} browser seed or stored-read violation${errors.length === 1 ? '' : 's'}`);
  process.exit(1);
}
